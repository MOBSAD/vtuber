"""vtuber.py — avatar 2D controlado pela webcam (estilo VTuber).

Rodar:  uv run vtuber.py
Atalhos: C calibrar · B trocar fundo · P ver câmera · H ocultar ajuda
         X inverter espelhamento · D debug (valores ao vivo)
         scroll = zoom · Esc/Q sair
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from dataclasses import dataclass, fields

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget

# ---------- sensibilidade (ajuste aqui) ----------
YAW_RANGE = 0.15      # quanto virar a cabeça para o avatar virar 100%
PITCH_RANGE = 0.10    # idem para cima/baixo
MOUTH_RANGE = 0.07    # abertura da boca para 100%
SMILE_RANGE = 0.05
BROW_RANGE = 0.015
CALIB_FRAMES = 20     # frames usados para calibrar o rosto neutro

# ---------- cores ----------
BACKGROUNDS = {"verde": QColor("#00b140"), "escuro": QColor("#1e1e2e"), "transparente": None}
SKIN = QColor("#ffdfc4")
HAIR = QColor("#5a4bb0")
HAIR_DARK = QColor("#41358a")
SHIRT = QColor("#3d7fd8")
COLLAR = QColor("#2f66b0")
INK = QColor("#2a2140")
IRIS = QColor("#5b9cf0")

NO_PEN = Qt.PenStyle.NoPen
NO_BRUSH = Qt.BrushStyle.NoBrush
ROUND = Qt.PenCapStyle.RoundCap


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class OneEuro:
    """Filtro One Euro: tira o tremor quando parado e quase não atrasa em movimento rápido."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self.t is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx += self._alpha(dt, self.d_cutoff) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(dt, cutoff) * (x - self.x)
        self.t = t
        return self.x


# campo: (min_cutoff, beta). Menor min_cutoff = mais suave (e mais atraso).
FILTERS = {
    "yaw": (1.0, 1.5), "pitch": (1.0, 1.5), "roll": (0.5, 4.0),
    "mouth": (4.0, 1.0), "smile": (1.5, 0.5), "brow": (1.5, 0.5),
    "eye_l": (10.0, 0.0), "eye_r": (10.0, 0.0),
}


# ======================================================================
#  Rastreamento do rosto
# ======================================================================
@dataclass
class Raw:
    """Medidas cruas (normalizadas pelo tamanho do rosto) de um frame."""
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    mouth: float = 0.0
    smile: float = 0.0
    brow: float = 0.0
    ear_left: float = 0.0    # olho que aparece à esquerda na tela (frame espelhado)
    ear_right: float = 0.0


def extract(lm, w: int, h: int) -> Raw:
    """Converte landmarks do MediaPipe FaceMesh em medidas simples."""
    def p(i):
        return lm[i].x * w, lm[i].y * h

    def d(a, b):
        return math.dist(p(a), p(b))

    def ear(i1, i2, i3, i4, i5, i6):
        return (d(i2, i6) + d(i3, i5)) / (2 * d(i1, i4) + 1e-6)

    face_h = d(10, 152) + 1e-6
    face_w = d(234, 454) + 1e-6
    mid_x = (p(234)[0] + p(454)[0]) / 2
    eye_y = (p(33)[1] + p(263)[1]) / 2
    (x1, y1), (x2, y2) = p(263), p(33)  # 263 fica à esquerda no frame espelhado

    return Raw(
        yaw=(p(1)[0] - mid_x) / face_w,
        pitch=(p(1)[1] - eye_y) / (p(152)[1] - eye_y + 1e-6),
        roll=math.atan2(y2 - y1, x2 - x1),
        mouth=d(13, 14) / face_h,
        smile=d(61, 291) / face_w,
        brow=(d(105, 159) + d(334, 386)) / 2 / face_h,
        ear_left=ear(263, 387, 385, 362, 380, 373),
        ear_right=ear(33, 160, 158, 133, 153, 144),
    )


class Tracker(QThread):
    """Lê a webcam e emite medidas do rosto. Imports pesados ficam aqui dentro."""
    updated = Signal(object, QImage)   # Raw | None, miniatura da câmera
    failed = Signal(str)

    def __init__(self, camera: int = 0):
        super().__init__()
        self.camera = camera
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        try:
            # O Qt aplica o locale do sistema (pt_BR usa vírgula decimal) e isso quebra
            # o protobuf do MediaPipe ("Invalid default '0.5'"). Força "C" para números.
            import locale
            locale.setlocale(locale.LC_NUMERIC, "C")
            import cv2
            import mediapipe as mp
            mesh_module = mp.solutions.face_mesh
        except (ImportError, AttributeError) as e:
            self.failed.emit(f"Dependência ausente ou incompatível ({e}). Use: uv run vtuber.py")
            return

        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            self.failed.emit(f"Não consegui abrir a webcam {self.camera} (tente --camera 1).")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        mesh = mesh_module.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    self.msleep(10)
                    continue
                frame = cv2.flip(frame, 1)  # espelho: mexeu pra direita, avatar vai pra direita
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                result = mesh.process(rgb)
                raw = None
                if result.multi_face_landmarks:
                    raw = extract(result.multi_face_landmarks[0].landmark, w, h)
                thumb = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).scaled(
                    160, 120, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                self.updated.emit(raw, thumb)
        finally:
            cap.release()
            mesh.close()


# ======================================================================
#  Avatar
# ======================================================================
@dataclass
class Pose:
    yaw: float = 0.0      # -1 (esquerda) .. 1 (direita)
    pitch: float = 0.0    # -1 (cima) .. 1 (baixo)
    roll: float = 0.0     # radianos, horário positivo
    mouth: float = 0.0    # 0..1
    smile: float = 0.0    # -1..1
    brow: float = 0.0     # -1 (franzida) .. 1 (levantada)
    eye_l: float = 1.0    # 0 fechado .. 1 aberto
    eye_r: float = 1.0


class Avatar(QWidget):
    def __init__(self, tracker: Tracker):
        super().__init__()
        self.tracker = tracker
        self.setWindowTitle("VTuber")
        self.resize(640, 720)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.pose = Pose()
        self.target = Pose()
        self.neutral: Raw | None = None
        self._samples: list[Raw] = []
        self.calibrating = True
        self.tracking = False
        self.error: str | None = None

        self.bg = "verde"
        self.show_hud = True
        self.show_preview = False
        self.show_debug = False
        self.flip = False
        self.last_raw: Raw | None = None
        self.filters = {k: OneEuro(*v) for k, v in FILTERS.items()}
        self.preview: QImage | None = None
        self.zoom = 1.0

        tracker.updated.connect(self.on_update)
        tracker.failed.connect(self.on_error)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    # ---------- dados do rastreador ----------
    def on_error(self, msg: str):
        self.error = msg

    def calibrate(self):
        self.calibrating = True
        self._samples = []

    def on_update(self, raw: Raw | None, thumb: QImage):
        self.preview = thumb
        self.tracking = raw is not None
        if raw is None:
            return
        if self.calibrating:
            self._samples.append(raw)
            if len(self._samples) >= CALIB_FRAMES:
                # mediana: uma piscada durante a calibração não estraga o neutro
                self.neutral = Raw(**{f.name: statistics.median(getattr(s, f.name) for s in self._samples)
                                      for f in fields(Raw)})
                for flt in self.filters.values():
                    flt.t = None
                self.calibrating = False
            return
        self.last_raw = raw
        t = time.monotonic()
        pose = self.to_pose(raw)
        for f in fields(Pose):
            setattr(pose, f.name, self.filters[f.name](getattr(pose, f.name), t))
        if self.flip:
            pose.yaw, pose.roll = -pose.yaw, -pose.roll
            pose.eye_l, pose.eye_r = pose.eye_r, pose.eye_l
        self.target = pose

    def to_pose(self, r: Raw) -> Pose:
        n = self.neutral

        def openness(e: float, e_neutral: float) -> float:
            # cada olho comparado ao próprio neutro (virar a cabeça muda um olho mais que o outro)
            return clamp((e / (e_neutral + 1e-6) - 0.5) / 0.3, 0.0, 1.0)

        mouth = (r.mouth - n.mouth) / MOUTH_RANGE
        return Pose(
            yaw=clamp((r.yaw - n.yaw) / YAW_RANGE, -1.3, 1.3),
            pitch=clamp((r.pitch - n.pitch) / PITCH_RANGE, -1.3, 1.3),
            roll=clamp(r.roll - n.roll, -0.6, 0.6),
            mouth=clamp(mouth - 0.05, 0.0, 1.0),
            smile=clamp((r.smile - n.smile) / SMILE_RANGE, -1.0, 1.0),
            brow=clamp((r.brow - n.brow) / BROW_RANGE, -1.0, 1.0),
            eye_l=openness(r.ear_left, n.ear_left),
            eye_r=openness(r.ear_right, n.ear_right),
        )

    # ---------- animação ----------
    def tick(self):
        for f in fields(Pose):
            cur, tgt = getattr(self.pose, f.name), getattr(self.target, f.name)
            if f.name.startswith("eye"):
                a = 0.8           # piscar precisa ser rápido
            elif f.name == "mouth":
                a = 0.6
            else:
                a = 0.5
            setattr(self.pose, f.name, cur + (tgt - cur) * a)
        self.update()

    # ---------- desenho ----------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = BACKGROUNDS[self.bg]
        if color is None:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            p.fillRect(self.rect(), Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        else:
            p.fillRect(self.rect(), color)

        st = self.pose
        t = time.monotonic()
        breathe = math.sin(t * 1.8) * 3

        p.save()
        p.translate(self.width() / 2, self.height() * 0.52)
        s = min(self.width(), self.height()) / 600 * self.zoom
        p.scale(s, s)
        self.draw_body(p, st, breathe)
        # a cabeça gira em torno da base do pescoço
        p.translate(st.yaw * 14, st.pitch * 10 + breathe * 0.6)
        p.translate(0, 120)
        p.rotate(math.degrees(st.roll))
        p.translate(0, -120)
        self.draw_head(p, st, t)
        p.restore()

        self.draw_overlay(p)

    def draw_body(self, p: QPainter, st: Pose, breathe: float):
        p.save()
        p.translate(-st.yaw * 8, breathe)
        p.setPen(NO_PEN)
        p.setBrush(SKIN)
        p.drawRoundedRect(QRectF(-32, 90, 64, 130), 20, 20)       # pescoço
        p.setBrush(SHIRT)
        p.drawRoundedRect(QRectF(-190, 190, 380, 220), 90, 90)    # ombros
        p.setBrush(COLLAR)
        p.drawPolygon(QPolygonF([QPointF(-52, 192), QPointF(0, 256), QPointF(52, 192)]))
        p.setBrush(SKIN)
        p.drawPolygon(QPolygonF([QPointF(-34, 192), QPointF(0, 238), QPointF(34, 192)]))
        p.restore()

    def draw_head(self, p: QPainter, st: Pose, t: float):
        p.setPen(NO_PEN)

        # cabelo de trás (move pouco → profundidade)
        p.save()
        p.translate(-st.yaw * 12, -st.pitch * 6)
        p.setBrush(HAIR_DARK)
        p.drawEllipse(QRectF(-158, -185, 316, 330))
        p.drawRoundedRect(QRectF(-158, -60, 56, 230), 28, 28)
        p.drawRoundedRect(QRectF(102, -60, 56, 230), 28, 28)
        p.restore()

        # orelhas + rosto
        p.setBrush(SKIN)
        p.drawEllipse(QRectF(-144, -10, 28, 46))
        p.drawEllipse(QRectF(116, -10, 28, 46))
        p.drawEllipse(QRectF(-130, -150, 260, 290))

        # traços do rosto (movem mais que o contorno)
        p.save()
        p.translate(st.yaw * 20, st.pitch * 16)
        p.setBrush(QColor(255, 120, 140, 70))
        p.drawEllipse(QPointF(-80, 50), 24, 14)
        p.drawEllipse(QPointF(80, 50), 24, 14)
        self.draw_eye(p, -65, -8, st.eye_l, st)
        self.draw_eye(p, 65, -8, st.eye_r, st)
        self.draw_brows(p, st)
        # nariz
        p.setPen(QPen(QColor("#e0a98a"), 3, Qt.PenStyle.SolidLine, ROUND))
        p.setBrush(NO_BRUSH)
        nose = QPainterPath()
        nose.moveTo(-5, 36)
        nose.quadTo(0, 44, 5, 36)
        p.drawPath(nose)
        self.draw_mouth(p, st)
        p.restore()

        # franja + ahoge (movem mais ainda → camada da frente)
        p.save()
        p.translate(st.yaw * 28, st.pitch * 20)
        p.setPen(NO_PEN)
        p.setBrush(HAIR)
        bangs = QPainterPath()
        bangs.moveTo(-142, -30)
        bangs.cubicTo(-160, -215, 160, -215, 142, -30)
        bangs.quadTo(125, -95, 85, -100)
        bangs.quadTo(70, -60, 40, -105)
        bangs.quadTo(10, -70, -20, -108)
        bangs.quadTo(-50, -80, -80, -105)
        bangs.quadTo(-125, -90, -142, -30)
        bangs.closeSubpath()
        p.drawPath(bangs)
        sway = math.sin(t * 2.2) * 6 - st.yaw * 10
        p.setPen(QPen(HAIR, 9, Qt.PenStyle.SolidLine, ROUND))
        p.setBrush(NO_BRUSH)
        ahoge = QPainterPath()
        ahoge.moveTo(0, -178)
        ahoge.quadTo(-22 + sway, -225, 14 + sway, -240)
        p.drawPath(ahoge)
        p.restore()

    def draw_eye(self, p: QPainter, cx: float, cy: float, openness: float, st: Pose):
        rx = 27.0
        p.save()
        p.translate(cx, cy)
        if openness > 0.12:
            ry = 30.0 * openness
            path = QPainterPath()
            path.addEllipse(QRectF(-rx, -ry, 2 * rx, 2 * ry))
            p.setPen(NO_PEN)
            p.setBrush(Qt.GlobalColor.white)
            p.drawPath(path)
            p.setClipPath(path)
            ix, iy = st.yaw * 9, st.pitch * 7
            p.setBrush(IRIS)
            p.drawEllipse(QPointF(ix, iy), 17, 20)
            p.setBrush(INK)
            p.drawEllipse(QPointF(ix, iy), 9, 11)
            p.setBrush(Qt.GlobalColor.white)
            p.drawEllipse(QPointF(ix + 6, iy - 8), 5, 5)
            p.setClipping(False)
            p.setPen(QPen(INK, 5, Qt.PenStyle.SolidLine, ROUND))
            p.setBrush(NO_BRUSH)
            p.drawArc(QRectF(-rx, -ry, 2 * rx, 2 * ry), 10 * 16, 160 * 16)  # pálpebra de cima
        else:
            p.setPen(QPen(INK, 5, Qt.PenStyle.SolidLine, ROUND))
            p.setBrush(NO_BRUSH)
            lid = QPainterPath()
            lid.moveTo(-rx, 0)
            lid.quadTo(0, 14, rx, 0)
            p.drawPath(lid)
        p.restore()

    def draw_brows(self, p: QPainter, st: Pose):
        p.setPen(QPen(HAIR_DARK, 8, Qt.PenStyle.SolidLine, ROUND))
        p.setBrush(NO_BRUSH)
        y = -68 - st.brow * 14
        for x in (-65, 65):
            brow = QPainterPath()
            brow.moveTo(x - 30, y + 4)
            brow.quadTo(x, y - 8, x + 30, y + 4)
            p.drawPath(brow)

    def draw_mouth(self, p: QPainter, st: Pose):
        half = clamp(26 + st.smile * 10 - st.mouth * 6, 16, 40)
        op = st.mouth * 38
        corner = -st.smile * 7
        p.save()
        p.translate(0, 80)
        path = QPainterPath()
        if op < 3:
            p.setPen(QPen(INK, 4, Qt.PenStyle.SolidLine, ROUND))
            p.setBrush(NO_BRUSH)
            path.moveTo(-half, corner)
            path.quadTo(0, 6 + max(st.smile, 0) * 14, half, corner)
            p.drawPath(path)
        else:
            path.moveTo(-half, corner)
            path.quadTo(0, -4, half, corner)
            path.quadTo(0, 2 * op + 4, -half, corner)
            path.closeSubpath()
            p.setPen(QPen(INK, 3, Qt.PenStyle.SolidLine, ROUND))
            p.setBrush(QColor("#7a1f3a"))
            p.drawPath(path)
            p.setClipPath(path)
            p.setPen(NO_PEN)
            p.setBrush(QColor("#ff8fa3"))
            p.drawEllipse(QPointF(0, op * 0.95 + 4), half * 0.6, max(op * 0.4, 1))
            p.setClipping(False)
        p.restore()

    def draw_overlay(self, p: QPainter):
        if self.show_preview and self.preview is not None:
            p.drawImage(10, 10, self.preview)
        if self.show_debug:
            st, r = self.pose, self.last_raw
            dbg = [
                f"yaw {st.yaw:+.2f}  pitch {st.pitch:+.2f}  roll {math.degrees(st.roll):+.0f} graus",
                f"boca {st.mouth:.2f}  sorriso {st.smile:+.2f}  sobrancelha {st.brow:+.2f}",
                f"olho esq {st.eye_l:.2f}  dir {st.eye_r:.2f}",
            ]
            if r:
                dbg.append(f"cru: boca {r.mouth:.3f}  ear {r.ear_left:.2f}/{r.ear_right:.2f}")
            p.setFont(QFont("monospace", 9))
            for i, line in enumerate(dbg):
                p.setPen(QColor(0, 0, 0, 160))
                p.drawText(13, 151 + i * 16, line)
                p.setPen(Qt.GlobalColor.white)
                p.drawText(12, 150 + i * 16, line)
        if not self.show_hud:
            return
        lines = []
        if self.error:
            lines.append(self.error)
        elif self.calibrating:
            lines.append("Calibrando… fique com o rosto neutro, olhando pra câmera")
        elif not self.tracking:
            lines.append("Rosto não detectado")
        lines.append("C calibrar · B fundo · P câmera · X espelhar · D debug · H ajuda · Esc sair")
        p.setFont(QFont("sans", 10))
        y = self.height() - 12 - 20 * (len(lines) - 1)
        for line in lines:
            p.setPen(QColor(0, 0, 0, 160))
            p.drawText(13, y + 1, line)
            p.setPen(Qt.GlobalColor.white)
            p.drawText(12, y, line)
            y += 20

    # ---------- interação ----------
    def set_bg(self, name: str):
        self.bg = name
        transparent = BACKGROUNDS[name] is None
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, transparent)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, transparent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, transparent)
        self.show()

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        elif k == Qt.Key.Key_C:
            self.calibrate()
        elif k == Qt.Key.Key_B:
            names = list(BACKGROUNDS)
            self.set_bg(names[(names.index(self.bg) + 1) % len(names)])
        elif k == Qt.Key.Key_P:
            self.show_preview = not self.show_preview
        elif k == Qt.Key.Key_H:
            self.show_hud = not self.show_hud
        elif k == Qt.Key.Key_X:
            self.flip = not self.flip
        elif k == Qt.Key.Key_D:
            self.show_debug = not self.show_debug

    def wheelEvent(self, e):
        factor = 1.08 if e.angleDelta().y() > 0 else 1 / 1.08
        self.zoom = clamp(self.zoom * factor, 0.4, 3.0)

    def mousePressEvent(self, e):
        # janela sem borda (fundo transparente): arrastar com o mouse
        if e.button() == Qt.MouseButton.LeftButton and self.windowFlags() & Qt.WindowType.FramelessWindowHint:
            handle = self.windowHandle()
            if handle:
                handle.startSystemMove()

    def closeEvent(self, e):
        self.tracker.stop()
        self.tracker.wait(2000)
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser(description="Avatar 2D controlado pela webcam")
    ap.add_argument("--camera", type=int, default=0, help="índice da webcam (padrão: 0)")
    ap.add_argument("--bg", choices=list(BACKGROUNDS), default="verde", help="fundo inicial")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    import locale
    locale.setlocale(locale.LC_NUMERIC, "C")  # veja Tracker.run
    tracker = Tracker(args.camera)
    win = Avatar(tracker)
    if args.bg != "verde":
        win.set_bg(args.bg)
    win.show()
    tracker.start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
