import sys
import os
import wave
import numpy as np
import time

from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QLabel,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QComboBox,
    QFrame,
    QMessageBox
)

from PyQt5.QtMultimedia import (
    QMediaPlayer,
    QMediaContent
)

from PyQt5.QtCore import QUrl, Qt, QThread, pyqtSignal, QTimer, QRect
from PyQt5.QtGui import QPainter, QPen, QColor, QFont

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ─────────────────────────────────────────────
# IMPORT DE TON PROGRAMME test.py
# ─────────────────────────────────────────────
from test import compresser


# ─────────────────────────────────────────────
# CANVAS SIGNAL TEMPOREL (hauteur augmentée)
# ─────────────────────────────────────────────
class WaveformCanvas(FigureCanvas):

    def __init__(self):
        self.fig = Figure(figsize=(30,20), facecolor="#0b0f19")   # Hauteur augmentée
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setup_style()
        self.setMinimumHeight(200)   # ou setFixedHeight(400)

    def setup_style(self):
        self.ax.set_facecolor("#0b0f19")
        self.ax.tick_params(colors="#94a3b8", labelsize=9)
        for spine in self.ax.spines.values():
            spine.set_color("#1e293b")

    def afficher_signal(self, signal, taux, titre, couleur="#06b6d4", max_points=10000):
        self.ax.clear()
        self.setup_style()

        if len(signal) > max_points:
            step = len(signal) // max_points
            indices = np.arange(0, len(signal), step)
            signal_dec = signal[indices]
            temps_dec = indices / taux
            self.ax.plot(temps_dec, signal_dec, color=couleur, linewidth=1)
            self.ax.fill_between(temps_dec, signal_dec, color=couleur, alpha=0.08)
        else:
            temps = np.arange(len(signal)) / taux
            self.ax.plot(temps, signal, color=couleur, linewidth=1)
            self.ax.fill_between(temps, signal, color=couleur, alpha=0.08)

        self.ax.set_title(titre, color="white", fontsize=11, fontweight="bold", loc="left", pad=8)
        self.ax.set_xlabel("Temps (s)", color="#64748b", fontsize=9)
        self.ax.set_ylabel("Amplitude", color="#64748b", fontsize=9)
        self.fig.tight_layout()
        self.draw()


# ─────────────────────────────────────────────
# WIDGET TIMER CIRCULAIRE (avec texte centré à l'intérieur)
# ─────────────────────────────────────────────
class CircularTimerWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(140, 100)
        self.elapsed_seconds = 0
        self.angle_offset = 0
        self.timer_animation = QTimer()
        self.timer_animation.timeout.connect(self.update_animation)
        self.timer_animation.start(50)  # 20 fps

    def set_elapsed(self, seconds):
        self.elapsed_seconds = seconds
        self.update()

    def update_animation(self):
        self.angle_offset = (self.angle_offset + 5) % 360
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Fond du widget
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#111827"))
        painter.drawRoundedRect(0, 0, self.width(), self.height(), 12, 12)

        # Coordonnées du cercle
        rect_centre = self.width() // 2
        taille_arc = 64
        x = rect_centre - (taille_arc // 2) - 25
        y = (self.height() - taille_arc) // 2

        # Arc de fond gris
        pen_fond = QPen(QColor("#4b5563"), 3)
        painter.setPen(pen_fond)
        painter.drawArc(x, y, taille_arc, taille_arc, 0 * 16, 360 * 16)

        # Arc de progression coloré
        progress = min(self.elapsed_seconds / 60.0, 1.0)   # 60 secondes = tour complet
        angle = int(360 * progress) * 16
        pen_progress = QPen(QColor("#22c55e"), 4)
        painter.setPen(pen_progress)
        painter.drawArc(x, y, taille_arc, taille_arc, self.angle_offset * 16, -angle)

        # Petit point indicateur (optionnel)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#22c55e"))
        painter.drawEllipse(x - 2, y + 24, 8, 8)

        # --- TEXTE CENTRÉ DANS LE CERCLE ---
        minutes = int(self.elapsed_seconds) // 60
        secondes = int(self.elapsed_seconds) % 60
        font = QFont("Consolas", 12, QFont.Bold)
        painter.setFont(font)
        painter.setPen(QColor("#38bdf8"))

        center_x = x + taille_arc // 2
        center_y = y + taille_arc // 2
        rect_texte = QRect(center_x - 35, center_y - 15, 70, 30)
        painter.drawText(rect_texte, Qt.AlignCenter, f"{minutes:02d}:{secondes:02d}")


# ─────────────────────────────────────────────
# THREAD DE COMPRESSION (pour ne pas bloquer l'interface)
# ─────────────────────────────────────────────
class CompressionThread(QThread):
    finished = pyqtSignal(bool, str)  # succès, message d'erreur ou chemin mp3
    progress = pyqtSignal(int)        # secondes écoulées (optionnel)

    def __init__(self, source, sortie, bitrate, qualite, gain_db):
        super().__init__()
        self.source = source
        self.sortie = sortie
        self.bitrate = bitrate
        self.qualite = qualite
        self.gain_db = gain_db

    def run(self):
        try:
            start = time.time()
            compresser(self.source, self.sortie, bitrate=self.bitrate,
                       qualite=self.qualite, gain_db=self.gain_db)
            elapsed = time.time() - start
            self.finished.emit(True, self.sortie)
        except Exception as e:
            self.finished.emit(False, str(e))


# ─────────────────────────────────────────────
# FENÊTRE PRINCIPALE
# ─────────────────────────────────────────────
class Fenetre(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Compression")
        self.setGeometry(100, 100, 1400, 850)

        self.chemin_wav = ""
        self.chemin_mp3 = ""
        self.txt_metriques = "Aucun fichier traité pour le moment."

        self.signal_original_cache = None
        self.taux_cache = None

        self.player_original = QMediaPlayer()
        self.player_compress = QMediaPlayer()

        # Timer pour compter les secondes pendant la compression
        self.compression_timer = QTimer()
        self.compression_timer.timeout.connect(self.update_compression_timer)
        self.compression_start_time = 0
        self.compression_thread = None

        self.init_ui()

    def init_ui(self):
        layout_global = QHBoxLayout()
        layout_global.setContentsMargins(0, 0, 0, 0)
        layout_global.setSpacing(0)

        # BARRE LATÉRALE (SIDEBAR GAUCHE)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        layout_sidebar = QVBoxLayout(sidebar)
        layout_sidebar.setContentsMargins(20, 25, 20, 25)
        layout_sidebar.setSpacing(20)

        self.btn_import = QPushButton("Importer")
        self.btn_import.setObjectName("btn_import")
        self.btn_import.clicked.connect(self.importer_audio)

        self.btn_compresser = QPushButton("COMPRESSER")
        self.btn_compresser.setObjectName("btn_compresser")
        self.btn_compresser.clicked.connect(self.lancer_compression)

        self.btn_metriques = QPushButton("MÉTRIQUES")
        self.btn_metriques.setObjectName("btn_metriques")
        self.btn_metriques.clicked.connect(self.ouvrir_boite_metriques)

        layout_sidebar.addWidget(self.btn_import)
        layout_sidebar.addWidget(self.btn_compresser)
        layout_sidebar.addWidget(self.btn_metriques)
        layout_sidebar.addSpacing(10)

        # Paramètres
        cadre_param = QFrame()
        cadre_param.setObjectName("cadre")
        layout_param = QVBoxLayout(cadre_param)
        layout_param.setContentsMargins(15, 15, 15, 15)
        layout_param.setSpacing(12)

        titre_param = QLabel("PARAMÈTRES D'ENCODAGE")
        titre_param.setObjectName("titre")
        layout_param.addWidget(titre_param)

        # Qualité
        v_box_q = QVBoxLayout()
        v_box_q.setSpacing(5)
        label_qualite = QLabel("Qualité du modèle")
        self.input_qualite = QLineEdit()
        self.input_qualite.setText("0.7")
        v_box_q.addWidget(label_qualite)
        v_box_q.addWidget(self.input_qualite)
        layout_param.addLayout(v_box_q)

        # Gain
        v_box_g = QVBoxLayout()
        v_box_g.setSpacing(5)
        label_gain = QLabel("Gain d'entrée (dB)")
        self.input_gain = QLineEdit()
        self.input_gain.setText("0")
        v_box_g.addWidget(label_gain)
        v_box_g.addWidget(self.input_gain)
        layout_param.addLayout(v_box_g)

        # Bitrate
        v_box_b = QVBoxLayout()
        v_box_b.setSpacing(5)
        label_bitrate = QLabel("Bitrate cible")
        self.combo_bitrate = QComboBox()
        self.combo_bitrate.addItems(["128k", "192k", "256k", "320k"])
        v_box_b.addWidget(label_bitrate)
        v_box_b.addWidget(self.combo_bitrate)
        layout_param.addLayout(v_box_b)

        layout_sidebar.addWidget(cadre_param)
        layout_sidebar.addStretch()
        layout_global.addWidget(sidebar)

        # CONTENU CENTRAL
        zone_centrale = QWidget()
        layout_zone_centrale = QVBoxLayout(zone_centrale)
        layout_zone_centrale.setContentsMargins(25, 25, 25, 25)
        layout_zone_centrale.setSpacing(20)

        # Graphe 1 (Original)
        h_layout_original = QHBoxLayout()
        h_layout_original.setSpacing(15)
        self.graph_original = WaveformCanvas()
        self.btn_play_original = QPushButton("▶")
        self.btn_play_original.setObjectName("btn_play_original_small")
        self.btn_play_original.setFixedSize(50, 50)
        self.btn_play_original.setToolTip("Écouter l'audio original")
        self.btn_play_original.clicked.connect(self.play_original)
        h_layout_original.addWidget(self.graph_original)
        h_layout_original.addWidget(self.btn_play_original)
        layout_zone_centrale.addLayout(h_layout_original)

        # Graphe 2 (Compressé)
        h_layout_compress = QHBoxLayout()
        h_layout_compress.setSpacing(15)
        self.graph_compress = WaveformCanvas()
        self.btn_play_compress = QPushButton("▶")
        self.btn_play_compress.setObjectName("btn_play_compress_small")
        self.btn_play_compress.setFixedSize(50, 50)
        self.btn_play_compress.setToolTip("Écouter l'audio compressé")
        self.btn_play_compress.clicked.connect(self.play_compressed)
        h_layout_compress.addWidget(self.graph_compress)
        h_layout_compress.addWidget(self.btn_play_compress)
        layout_zone_centrale.addLayout(h_layout_compress)

        # Timer circulaire
        layout_bas_droite = QHBoxLayout()
        layout_bas_droite.addStretch()
        self.timer_widget = CircularTimerWidget()
        layout_bas_droite.addWidget(self.timer_widget)
        layout_zone_centrale.addLayout(layout_bas_droite)

        layout_global.addWidget(zone_centrale, stretch=1)
        self.setLayout(layout_global)

        # Stylesheet (identique)
        self.setStyleSheet("""
            QWidget {
                background-color: #0b0f19;
                color: #f1f5f9;
                font-family: 'Segoe UI', sans-serif;
                font-size: 14px;
            }

            QFrame#sidebar {
                background-color: #111827;
                border-right: 1px solid #1e293b;
                max-width: 280px;
                min-width: 280px;
            }

            QPushButton#btn_import {
                background-color: #1e293b;
                border: 1px solid #334155;
                padding: 12px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton#btn_import:hover { background-color: #334155; }

            QPushButton#btn_compresser {
                background-color: #06b6d4;
                border: none;
                color: #0b0f19;
                padding: 12px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton#btn_compresser:hover { background-color: #22d3ee; }

            QPushButton#btn_metriques {
                background-color: #10b981;
                border: none;
                color: #0b0f19;
                padding: 12px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton#btn_metriques:hover { background-color: #34d399; }

            QPushButton#btn_play_original_small {
                background-color: #111827;
                border: 1px solid #1e293b;
                border-radius: 22px;
                color: #06b6d4;
                font-size: 16px;
            }
            QPushButton#btn_play_original_small:hover {
                background-color: #1e293b;
                border: 1px solid #06b6d4;
                color: #22d3ee;
            }

            QPushButton#btn_play_compress_small {
                background-color: #111827;
                border: 1px solid #1e293b;
                border-radius: 22px;
                color: #06b6d4;
                font-size: 16px;
            }
            QPushButton#btn_play_compress_small:hover {
                background-color: #1e293b;
                border: 1px solid #06b6d4;
                color: #22d3ee;
            }

            QLineEdit, QComboBox {
                background-color: #0b0f19;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 8px;
                color: white;
            }
            QLineEdit:focus, QComboBox:focus { border: 1px solid #06b6d4; }

            QLabel { color: #94a3b8; font-size: 13px; font-weight: 500; }

            QFrame#cadre {
                background-color: #111827;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }

            #titre { font-size: 13px; font-weight: bold; color: #f8fafc; }
        """)

    # ─────────────────────────────────────────
    # FONCTIONS LOGICIELLES
    # ─────────────────────────────────────────
    def importer_audio(self):
        fichier, _ = QFileDialog.getOpenFileName(self, "Choisir WAV", "", "WAV Files (*.wav)")
        if fichier:
            self.chemin_wav = fichier
            self.signal_original_cache, self.taux_cache = self.lire_signal_wav(fichier)
            self.graph_original.afficher_signal(
                self.signal_original_cache, self.taux_cache,
                "Signal Temporel Audio Source (WAV)", "#06b6d4"
            )

    def lire_signal_wav(self, chemin):
        with wave.open(chemin, 'rb') as wav:
            taux = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            signal = np.frombuffer(frames, dtype=np.int16)
        return signal / 32768.0, taux

    def lancer_compression(self):
        if self.chemin_wav == "":
            QMessageBox.warning(self, "Erreur", "Veuillez d'abord importer un fichier WAV.")
            return

        qualite = float(self.input_qualite.text())
        gain = float(self.input_gain.text())
        bitrate = self.combo_bitrate.currentText()

        dossier_sortie = r"E:\Compression"
        os.makedirs(dossier_sortie, exist_ok=True)
        nom = os.path.splitext(os.path.basename(self.chemin_wav))[0]
        self.chemin_mp3 = os.path.join(dossier_sortie, nom + "_compressed.mp3")

        # Désactiver le bouton de compression pendant l'opération
        self.btn_compresser.setEnabled(False)
        self.btn_compresser.setText("COMPRESSION...")

        # Démarrer le timer de l'interface
        self.compression_start_time = time.time()
        self.compression_timer.start(100)  # toutes les 100 ms
        self.timer_widget.set_elapsed(0)

        # Lancer le thread de compression
        self.compression_thread = CompressionThread(self.chemin_wav, self.chemin_mp3,
                                                    bitrate, qualite, gain)
        self.compression_thread.finished.connect(self.on_compression_finished)
        self.compression_thread.start()

    def update_compression_timer(self):
        elapsed = time.time() - self.compression_start_time
        self.timer_widget.set_elapsed(elapsed)

    def on_compression_finished(self, success, result):
        self.compression_timer.stop()
        self.btn_compresser.setEnabled(True)
        self.btn_compresser.setText("COMPRESSER")
        
        if not success:
            QMessageBox.critical(self, "Erreur Compression", result)
            return

        # Compression réussie, result contient le chemin du MP3
        self.chemin_mp3 = result

        # Rafraîchir l'affichage original (cache ou relecture)
        if self.signal_original_cache is not None and self.taux_cache is not None:
            self.graph_original.afficher_signal(
                self.signal_original_cache, self.taux_cache,
                "Signal Temporel Audio Source (WAV)", "#06b6d4"
            )
            sig_affiche = self.signal_original_cache
            taux_affiche = self.taux_cache
        else:
            sig_affiche, taux_affiche = self.lire_signal_wav(self.chemin_wav)
            self.graph_original.afficher_signal(sig_affiche, taux_affiche, "Signal Temporel Audio Source (WAV)", "#06b6d4")

        # Affichage du signal compressé (simulation)
        self.graph_compress.afficher_signal(
            sig_affiche, taux_affiche,
            f"Audio Compressé ", "#a855f7"
        )

        # Métriques
        t_orig = os.path.getsize(self.chemin_wav) / 1024
        t_comp = os.path.getsize(self.chemin_mp3) / 1024
        ratio = t_orig / t_comp

        # Calcul du temps de compression
        temps_compression = time.time() - self.compression_start_time

        self.txt_metriques = (
            f"Taille du fichier original: {t_orig:.1f} Ko\n"
            f"Taille du fichier compressé : {t_comp:.1f} Ko\n"
            f"Taux de compression : {ratio:.2f}x\n"
            f"Bitrate cible de l'encodeur : {self.combo_bitrate.currentText()}\n"
            f"Temps de compression : {temps_compression:.2f} secondes"
        )

    def ouvrir_boite_metriques(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("Métriques d'Encodage Audio")
        msg.setIcon(QMessageBox.Information)
        msg.setText(self.txt_metriques)
        msg.setStyleSheet("""
            QMessageBox { background-color: #111827; }
            QLabel { color: #e2e8f0; font-family: 'Consolas', monospace; font-size: 13px; }
            QPushButton { background-color: #1e293b; color: white; border: 1px solid #334155; padding: 6px 18px; border-radius: 4px; }
            QPushButton:hover { background-color: #334155; }
        """)
        msg.exec_()

    def play_original(self):
        if self.chemin_wav != "":
            self.player_original.setMedia(QMediaContent(QUrl.fromLocalFile(self.chemin_wav)))
            self.player_original.play()

    def play_compressed(self):
        if self.chemin_mp3 != "":
            self.player_compress.setMedia(QMediaContent(QUrl.fromLocalFile(self.chemin_mp3)))
            self.player_compress.play()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    fenetre = Fenetre()
    fenetre.show()
    sys.exit(app.exec_())