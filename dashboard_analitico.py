import sys
import cv2
import csv
import os
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel,
    QVBoxLayout, QWidget, QHBoxLayout, QPushButton
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
from ultralytics import YOLO

# Librerías para integrar gráficos de Matplotlib en PyQt5
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


# =========================================================
# 1. HILO DE VIDEO
# =========================================================
# Esta clase se ejecuta en segundo plano para evitar que
# la interfaz gráfica se congele mientras se procesa el video.
#
# Funciones principales:
# - Capturar video desde la cámara
# - Ejecutar YOLOv8 Pose
# - Detectar personas
# - Identificar manos levantadas
# - Detectar posibles distracciones
# - Enviar métricas a la interfaz
# =========================================================
class VideoThread(QThread):

    # Señal para enviar imágenes procesadas a la interfaz
    change_pixmap_signal = pyqtSignal(QImage)

    # Señal para enviar métricas:
    # (aforo_total, manos_levantadas, distraidos)
    metricas_signal = pyqtSignal(int, int, int)

    def run(self):

        # Carga del modelo YOLOv8 Pose
        # Este modelo detecta personas y puntos clave del cuerpo
        modelo = YOLO('yolov8n-pose.pt')

        # Captura de video desde la webcam
        cap = cv2.VideoCapture(0)

        # Diccionario donde se almacenan las métricas
        # acumuladas de cada persona detectada
        self.registro_acumulado = {}

        # Cantidad mínima de frames consecutivos necesarios
        # para considerar válida una acción.
        #
        # Esto evita contar falsos positivos o movimientos rápidos.
        UMBRAL_FRAMES = 25

        # Bucle principal del procesamiento de video
        while True:

            exito, frame = cap.read()

            # Si no se pudo leer el frame, continuar
            if not exito:
                continue

            # =====================================================
            # TRACKING DE PERSONAS
            # =====================================================
            # persist=True permite mantener IDs estables
            # para cada persona entre frames.
            #
            # ByteTrack se usa para el seguimiento.
            # =====================================================
            resultados = modelo.track(
                frame,
                persist=True,
                conf=0.7,
                device='cpu',
                tracker="bytetrack.yaml"
            )

            # Variables temporales para métricas actuales
            aforo_total = 0
            manos_levantadas_actual = 0
            alumnos_distraidos_actual = 0

            # =====================================================
            # RECORRIDO DE RESULTADOS DETECTADOS
            # =====================================================
            for resultado in resultados:

                # Genera un frame anotado con las detecciones
                frame_anotado = resultado.plot()

                # Cantidad total de personas detectadas
                aforo_total = len(resultado.boxes)

                # Validamos que existan puntos clave e IDs
                if (
                    resultado.keypoints is not None and
                    len(resultado.keypoints.xy) > 0 and
                    resultado.boxes.id is not None
                ):

                    # Puntos clave del cuerpo
                    keypoints_personas = resultado.keypoints.xy

                    # IDs únicos asignados por el tracker
                    ids = resultado.boxes.id.int().cpu().tolist()

                    # Recorremos cada persona detectada
                    for i, kp in enumerate(keypoints_personas):

                        # Validación de índice
                        if i < len(ids):

                            id_persona = ids[i]

                            # =================================================
                            # INICIALIZACIÓN DEL REGISTRO DE CADA PERSONA
                            # =================================================
                            # Se crea una estructura para guardar:
                            # - participaciones
                            # - distracciones
                            # - control antirrebote
                            # =================================================
                            if id_persona not in self.registro_acumulado:

                                self.registro_acumulado[id_persona] = {

                                    "participaciones": 0,
                                    "distracciones": 0,

                                    "frames_consecutivos_mano": 0,
                                    "frames_consecutivos_distraido": 0,

                                    "mano_contada": False,
                                    "distraccion_contada": False
                                }

                            # =================================================
                            # VALIDACIÓN DE PUNTOS CLAVE
                            # =================================================
                            # YOLO Pose entrega varios puntos:
                            #
                            # 0  -> nariz
                            # 5  -> hombro izquierdo
                            # 6  -> hombro derecho
                            # 9  -> muñeca izquierda
                            # 10 -> muñeca derecha
                            # =================================================
                            if len(kp) >= 11:

                                # Coordenada Y de la nariz
                                nariz_y = float(kp[0][1])

                                # Promedio vertical de ambos hombros
                                h_promedio_y = (
                                    float(kp[5][1]) +
                                    float(kp[6][1])
                                ) / 2

                                # =================================================
                                # DETECCIÓN DE MANO LEVANTADA
                                # =================================================
                                # En coordenadas de imagen:
                                # un valor Y menor significa "más arriba"
                                #
                                # Si alguna muñeca está más arriba
                                # que su respectivo hombro:
                                # -> mano levantada
                                # =================================================
                                mano_arriba = (
                                    float(kp[9][1]) < float(kp[5][1]) or
                                    float(kp[10][1]) < float(kp[6][1])
                                )

                                # =================================================
                                # DETECCIÓN DE POSIBLE DISTRACCIÓN
                                # =================================================
                                # Se compara la distancia vertical entre
                                # la nariz y los hombros.
                                #
                                # Si la cabeza está muy inclinada
                                # podría indicar distracción.
                                # =================================================
                                distraido = (
                                    (h_promedio_y - nariz_y) < 30
                                )

                                # Conteo visual instantáneo
                                if mano_arriba:
                                    manos_levantadas_actual += 1

                                if distraido:
                                    alumnos_distraidos_actual += 1

                                # =================================================
                                # LÓGICA ANTIRREBOTE - PARTICIPACIÓN
                                # =================================================
                                # Solo se cuenta una participación si:
                                #
                                # - La mano permanece levantada
                                #   durante varios frames consecutivos
                                #
                                # Esto evita múltiples conteos por
                                # pequeños movimientos.
                                # =================================================
                                if mano_arriba:

                                    self.registro_acumulado[id_persona][
                                        "frames_consecutivos_mano"
                                    ] += 1

                                    if (
                                        self.registro_acumulado[id_persona][
                                            "frames_consecutivos_mano"
                                        ] >= UMBRAL_FRAMES
                                        and
                                        not self.registro_acumulado[id_persona][
                                            "mano_contada"
                                        ]
                                    ):

                                        self.registro_acumulado[id_persona][
                                            "participaciones"
                                        ] += 1

                                        self.registro_acumulado[id_persona][
                                            "mano_contada"
                                        ] = True

                                else:

                                    # Reinicia el contador si baja la mano
                                    self.registro_acumulado[id_persona][
                                        "frames_consecutivos_mano"
                                    ] = 0

                                    self.registro_acumulado[id_persona][
                                        "mano_contada"
                                    ] = False

                                # =================================================
                                # LÓGICA ANTIRREBOTE - DISTRACCIÓN
                                # =================================================
                                if distraido:

                                    self.registro_acumulado[id_persona][
                                        "frames_consecutivos_distraido"
                                    ] += 1

                                    if (
                                        self.registro_acumulado[id_persona][
                                            "frames_consecutivos_distraido"
                                        ] >= UMBRAL_FRAMES
                                        and
                                        not self.registro_acumulado[id_persona][
                                            "distraccion_contada"
                                        ]
                                    ):

                                        self.registro_acumulado[id_persona][
                                            "distracciones"
                                        ] += 1

                                        self.registro_acumulado[id_persona][
                                            "distraccion_contada"
                                        ] = True

                                else:

                                    # Reinicia contador si deja de distraerse
                                    self.registro_acumulado[id_persona][
                                        "frames_consecutivos_distraido"
                                    ] = 0

                                    self.registro_acumulado[id_persona][
                                        "distraccion_contada"
                                    ] = False

            # =====================================================
            # CONVERSIÓN DE FRAME A FORMATO QT
            # =====================================================
            rgb_image = cv2.cvtColor(frame_anotado, cv2.COLOR_BGR2RGB)

            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w

            convert_to_Qt_format = QImage(
                rgb_image.data,
                w,
                h,
                bytes_per_line,
                QImage.Format_RGB888
            )

            # Escalado de imagen para mostrar en la interfaz
            p = convert_to_Qt_format.scaled(
                640,
                480,
                Qt.KeepAspectRatio
            )

            # Envío de imagen y métricas a la interfaz
            self.change_pixmap_signal.emit(p)

            self.metricas_signal.emit(
                aforo_total,
                manos_levantadas_actual,
                alumnos_distraidos_actual
            )


# =========================================================
# 2. CLASE DEL GRÁFICO
# =========================================================
# Esta clase crea un gráfico dinámico usando Matplotlib.
#
# El gráfico muestra:
# - Participaciones acumuladas
# - Distracciones acumuladas
# =========================================================
class CanvasGrafico(FigureCanvas):

    def __init__(self, parent=None, width=5, height=4, dpi=100):

        fig = Figure(figsize=(width, height), dpi=dpi)

        self.axes = fig.add_subplot(111)

        super().__init__(fig)

    def actualizar_grafico(
        self,
        total_participaciones,
        total_distracciones
    ):

        # Limpia el gráfico anterior
        self.axes.clear()

        categorias = ['Participaciones', 'Distracciones']

        valores = [
            total_participaciones,
            total_distracciones
        ]

        colores = ['#27ae60', '#c0392b']

        # Creación del gráfico de barras
        self.axes.bar(
            categorias,
            valores,
            color=colores
        )

        self.axes.set_title(
            'Historial Acumulado de la Clase'
        )

        # Ajuste automático del límite vertical
        self.axes.set_ylim(
            0,
            max(valores) + 5 if max(valores) > 0 else 10
        )

        # Redibuja el gráfico actualizado
        self.draw()


# =========================================================
# 3. INTERFAZ PRINCIPAL
# =========================================================
# Esta clase administra:
# - La ventana principal
# - El video en vivo
# - El gráfico estadístico
# - La exportación de reportes
# =========================================================
class DashboardAnalitico(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "Sistema Inteligente UPN - Dashboard Analítico"
        )

        self.setGeometry(100, 100, 1100, 600)

        # =====================================================
        # CONTENEDOR PRINCIPAL
        # =====================================================
        widget_central = QWidget()

        layout_principal = QHBoxLayout()

        # =====================================================
        # PANEL IZQUIERDO -> VIDEO
        # =====================================================
        self.label_video = QLabel(self)

        self.label_video.setFixedSize(640, 480)

        self.label_video.setStyleSheet(
            "background-color: black;"
            "border: 2px solid #bdc3c7;"
        )

        layout_principal.addWidget(self.label_video)

        # =====================================================
        # PANEL DERECHO -> MÉTRICAS Y GRÁFICO
        # =====================================================
        layout_derecho = QVBoxLayout()

        self.label_titulo = QLabel(
            "Análisis Pedagógico",
            self
        )

        self.label_titulo.setStyleSheet(
            "font-size: 24px;"
            "font-weight: bold;"
            "color: #2c3e50;"
        )

        # =====================================================
        # MÉTRICAS EN TIEMPO REAL
        # =====================================================

        self.label_aforo = QLabel("Aforo Actual: 0 personas", self)
        self.label_aforo.setStyleSheet(
            "font-size: 18px;"
            "font-weight: bold;"
        )

        self.label_manos = QLabel("Manos levantadas: 0", self)
        self.label_manos.setStyleSheet(
            "font-size: 18px;"
            "color: #27ae60;"
        )

        self.label_distraidos = QLabel("Posibles distraídos: 0", self)
        self.label_distraidos.setStyleSheet(
            "font-size: 18px;"
            "color: #c0392b;"
        )

        # Gráfico dinámico
        self.canvas = CanvasGrafico(
            self,
            width=4,
            height=3
        )

        # Botón para exportar el reporte
        self.btn_exportar = QPushButton(
            "Exportar Reporte Final (CSV)",
            self
        )

        self.btn_exportar.setStyleSheet(
            "background-color: #2980b9;"
            "color: white;"
            "font-weight: bold;"
            "padding: 10px;"
        )

        # Evento del botón
        self.btn_exportar.clicked.connect(
            self.guardar_datos_csv
        )

        # Agregamos widgets al panel derecho
        layout_derecho.addWidget(self.label_titulo)

        # Métricas en tiempo real
        layout_derecho.addWidget(self.label_aforo)
        layout_derecho.addWidget(self.label_manos)
        layout_derecho.addWidget(self.label_distraidos)

        # Gráfico estadístico
        layout_derecho.addWidget(self.canvas)
        layout_derecho.addWidget(self.btn_exportar)

        # Agregamos el panel derecho al principal
        layout_principal.addLayout(layout_derecho)

        widget_central.setLayout(layout_principal)

        self.setCentralWidget(widget_central)

        # =====================================================
        # CONFIGURACIÓN DEL HILO DE VIDEO
        # =====================================================
        self.hilo_video = VideoThread()

        self.hilo_video.change_pixmap_signal.connect(
            self.actualizar_imagen
        )

        self.hilo_video.metricas_signal.connect(
            self.actualizar_metricas
        )

        # Inicia el procesamiento
        self.hilo_video.start()

        # =====================================================
        # TEMPORIZADOR DEL GRÁFICO
        # =====================================================
        # Actualiza estadísticas cada 2 segundos
        # =====================================================
        self.timer_grafico = QTimer()

        self.timer_grafico.timeout.connect(
            self.refrescar_estadisticas
        )

        self.timer_grafico.start(2000)

    # =========================================================
    # ACTUALIZAR VIDEO EN LA INTERFAZ
    # =========================================================
    def actualizar_imagen(self, cv_img):

        self.label_video.setPixmap(
            QPixmap.fromImage(cv_img)
        )

    # =========================================================
    # ACTUALIZAR MÉTRICAS EN TIEMPO REAL
    # =========================================================
    def actualizar_metricas(self, aforo, manos, distraidos):

        # Personas detectadas actualmente
        self.label_aforo.setText(
            f"Aforo Actual: {aforo} personas"
        )

        # Personas levantando la mano
        self.label_manos.setText(
            f"Manos levantadas: {manos}"
        )

        # Personas posiblemente distraídas
        self.label_distraidos.setText(
            f"Posibles distraídos: {distraidos}"
        )

    # =========================================================
    # REFRESCAR DATOS DEL GRÁFICO
    # =========================================================
    def refrescar_estadisticas(self):

        # Suma total de participaciones
        total_p = sum(
            d["participaciones"]
            for d in self.hilo_video.registro_acumulado.values()
        )

        # Suma total de distracciones
        total_d = sum(
            d["distracciones"]
            for d in self.hilo_video.registro_acumulado.values()
        )

        # Actualiza el gráfico
        self.canvas.actualizar_grafico(
            total_p,
            total_d
        )

    # =========================================================
    # EXPORTAR REPORTE CSV
    # =========================================================
    # Guarda:
    # - Fecha
    # - ID del estudiante
    # - Participaciones
    # - Distracciones
    # =========================================================
    def guardar_datos_csv(self):

        nombre = "reporte_analitico.csv"

        with open(
            nombre,
            mode='a',
            newline='',
            encoding='utf-8'
        ) as f:

            writer = csv.writer(f)

            # Si el archivo está vacío,
            # escribir encabezados
            if (
                not os.path.isfile(nombre)
                or os.stat(nombre).st_size == 0
            ):

                writer.writerow([
                    "Fecha",
                    "ID",
                    "Participaciones",
                    "Distracciones"
                ])

            ahora = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            # Guardar datos acumulados
            for id_est, datos in (
                self.hilo_video.registro_acumulado.items()
            ):

                writer.writerow([
                    ahora,
                    f"Estudiante {id_est}",
                    datos["participaciones"],
                    datos["distracciones"]
                ])

        # Retroalimentación visual del botón
        self.btn_exportar.setText(
            "¡Reporte Guardado!"
        )

        # Restaurar texto original luego de 1.5 segundos
        QTimer.singleShot(
            1500,
            lambda: self.btn_exportar.setText(
                "Exportar Reporte Final (CSV)"
            )
        )


# =========================================================
# PUNTO DE INICIO DEL PROGRAMA
# =========================================================
if __name__ == '__main__':

    app = QApplication(sys.argv)

    ventana = DashboardAnalitico()

    ventana.show()

    sys.exit(app.exec_())