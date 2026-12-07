
import json
import sys
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QLabel,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QGroupBox,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from rf_analyzer.ml.inference import RFSignalPredictor
from rf_analyzer.dsp.core import (
    analyze_signal as analyze_iq_features,
    get_backend_info,
)


CLASS_NAMES = [
    "BPSK",
    "QPSK",
    "8PSK",
    "QAM16",
    "QAM64",
    "CPFSK",
    "GFSK",
    "PAM4",
]


FEATURE_NAMES = {
    "rms": "RMS",
    "mean_i": "Mean I",
    "mean_q": "Mean Q",
    "rms_i": "RMS I",
    "rms_q": "RMS Q",
    "peak_amplitude": "Peak amplitude",
    "average_power": "Average power",
    "dc_offset": "DC offset",
}


class SignalPlot(FigureCanvasQTAgg):
    def __init__(self):
        self.figure = Figure(figsize=(10, 5))
        super().__init__(self.figure)

        self.ax_iq = self.figure.add_subplot(121)
        self.ax_spectrum = self.figure.add_subplot(122)

        self.figure.subplots_adjust(
            left=0.08,
            right=0.97,
            bottom=0.15,
            top=0.88,
            wspace=0.3,
        )

        self.show_empty()

    def show_empty(self):
        self.ax_iq.clear()
        self.ax_spectrum.clear()

        self.ax_iq.set_title("Временная форма IQ-сигнала")
        self.ax_iq.set_xlabel("IQ-отсчёты")
        self.ax_iq.set_ylabel("Амплитуда")
        self.ax_iq.grid(True, alpha=0.3)

        self.ax_spectrum.set_title("Амплитудный спектр")
        self.ax_spectrum.set_xlabel("Частотные отсчёты")
        self.ax_spectrum.set_ylabel("Амплитуда")
        self.ax_spectrum.grid(True, alpha=0.3)

        self.draw()

    def plot_signal(self, signal):
        self.ax_iq.clear()
        self.ax_spectrum.clear()

        samples = np.arange(signal.shape[1])

        self.ax_iq.plot(
            samples,
            signal[0],
            label="Канал I",
            color="#2998e8",
        )

        self.ax_iq.plot(
            samples,
            signal[1],
            label="Канал Q",
            color="#e89a35",
        )

        self.ax_iq.set_title("Временная форма IQ-сигнала")
        self.ax_iq.set_xlabel("IQ-отсчёты")
        self.ax_iq.set_ylabel("Амплитуда")
        self.ax_iq.legend()
        self.ax_iq.grid(True, alpha=0.3)

        complex_signal = signal[0] + 1j * signal[1]

        spectrum = np.fft.fftshift(
            np.fft.fft(complex_signal)
        )

        amplitude = np.abs(spectrum) / len(spectrum)

        frequencies = np.fft.fftshift(
            np.fft.fftfreq(len(complex_signal))
        )

        self.ax_spectrum.plot(
            frequencies,
            amplitude,
            color="#36b879",
        )

        self.ax_spectrum.set_title("Амплитудный спектр")
        self.ax_spectrum.set_xlabel("Нормированная частота")
        self.ax_spectrum.set_ylabel("Амплитуда")
        self.ax_spectrum.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.draw()


class RFSignalAnalyzerWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("RF Signal Analyzer")
        self.setMinimumSize(1100, 900)

        self.predictor = None
        self.signal = None
        self.file_path = None

        self.create_interface()
        self.load_model()

    def create_interface(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(14)

        title = QLabel("RF SIGNAL ANALYZER")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("""
            font-size: 26px;
            font-weight: bold;
            color: #2998e8;
            padding: 10px;
        """)

        subtitle = QLabel(
            "Интеллектуальный анализатор цифровых радиосигналов"
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("color: #8995a5; font-size: 13px;")

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        # Загрузка сигнала
        file_group = QGroupBox("Загрузка радиосигнала")
        file_layout = QHBoxLayout(file_group)

        self.load_button = QPushButton("Выбрать JSON-файл")
        self.load_button.clicked.connect(self.load_signal)

        self.file_label = QLabel("Файл не выбран")
        self.file_label.setWordWrap(True)

        self.analyze_button = QPushButton("Анализировать сигнал")
        self.analyze_button.clicked.connect(self.analyze_signal)
        self.analyze_button.setEnabled(False)

        file_layout.addWidget(self.load_button)
        file_layout.addWidget(self.file_label, 1)
        file_layout.addWidget(self.analyze_button)

        main_layout.addWidget(file_group)

        # Результат классификации
        result_group = QGroupBox("Результат анализа")
        result_layout = QGridLayout(result_group)

        result_layout.addWidget(QLabel("Определённая модуляция:"), 0, 0)
        result_layout.addWidget(QLabel("Оценка Softmax:"), 0, 1)
        result_layout.addWidget(QLabel("Модель:"), 0, 2)

        self.class_value = QLabel("—")
        self.confidence_value = QLabel("—")
        self.model_value = QLabel("—")

        for label in (
            self.class_value,
            self.confidence_value,
            self.model_value,
        ):
            label.setStyleSheet("""
                font-size: 20px;
                font-weight: bold;
                color: #2998e8;
                padding: 5px;
            """)

        result_layout.addWidget(self.class_value, 1, 0)
        result_layout.addWidget(self.confidence_value, 1, 1)
        result_layout.addWidget(self.model_value, 1, 2)

        main_layout.addWidget(result_group)

        # DSP-характеристики
        dsp_group = QGroupBox("Характеристики IQ-сигнала (DSP)")
        dsp_layout = QGridLayout(dsp_group)

        self.feature_values = {}

        for index, (key, title_text) in enumerate(
            FEATURE_NAMES.items()
        ):
            row = index // 4
            column = index % 4

            name_label = QLabel(title_text)
            name_label.setStyleSheet(
                "color: #8995a5; font-size: 12px;"
            )

            value_label = QLabel("—")
            value_label.setStyleSheet("""
                font-size: 16px;
                font-weight: bold;
                color: #36b879;
                padding: 4px;
            """)

            dsp_layout.addWidget(name_label, row * 2, column)
            dsp_layout.addWidget(value_label, row * 2 + 1, column)

            self.feature_values[key] = value_label

        self.backend_value = QLabel("DSP Backend: —")
        self.backend_value.setStyleSheet("""
            color: #2998e8;
            font-weight: bold;
            padding: 6px;
        """)

        dsp_layout.addWidget(self.backend_value, 4, 0, 1, 4)

        main_layout.addWidget(dsp_group)

        # Графики
        plot_group = QGroupBox("Визуализация радиосигнала")
        plot_layout = QVBoxLayout(plot_group)

        self.plot = SignalPlot()
        plot_layout.addWidget(self.plot)

        main_layout.addWidget(plot_group, 3)

        # Вероятности классов
        probability_group = QGroupBox(
            "Вероятности классов (Softmax)"
        )
        probability_layout = QGridLayout(probability_group)

        self.probability_bars = {}

        for index, class_name in enumerate(CLASS_NAMES):
            row = index // 2
            column = (index % 2) * 2

            name_label = QLabel(class_name)

            bar = QProgressBar()
            bar.setRange(0, 10000)
            bar.setValue(0)
            bar.setFormat("%p%")
            bar.setMinimumWidth(180)

            probability_layout.addWidget(name_label, row, column)
            probability_layout.addWidget(bar, row, column + 1)

            self.probability_bars[class_name] = bar

        main_layout.addWidget(probability_group, 1)

        # Строка состояния
        self.status_label = QLabel("Инициализация программы...")
        self.status_label.setStyleSheet(
            "color: #8995a5; padding: 5px;"
        )

        main_layout.addWidget(self.status_label)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #111722;
            }

            QWidget {
                color: #e4eaf2;
                font-family: Arial;
                font-size: 13px;
            }

            QGroupBox {
                border: 1px solid #354256;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px;
                font-weight: bold;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
            }

            QPushButton {
                background-color: #287bd1;
                border: none;
                border-radius: 6px;
                padding: 10px 16px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #3994ee;
            }

            QPushButton:disabled {
                background-color: #465365;
                color: #aab3bf;
            }

            QProgressBar {
                border: 1px solid #354256;
                border-radius: 4px;
                background-color: #202b3a;
                text-align: center;
            }

            QProgressBar::chunk {
                background-color: #2998e8;
                border-radius: 3px;
            }
        """)

    def load_model(self):
        try:
            self.status_label.setText(
                "Загрузка модели best_model_v2.pt..."
            )

            QApplication.processEvents()

            self.predictor = RFSignalPredictor()

            backend = get_backend_info()

            self.backend_value.setText(
                f"DSP Backend: {backend['active_backend']}"
            )

            self.status_label.setText(
                "Модель загружена. Программа готова к работе."
            )

        except Exception as error:
            self.status_label.setText("Ошибка загрузки модели.")

            QMessageBox.critical(
                self,
                "Ошибка модели",
                f"Не удалось загрузить модель:\n{error}",
            )

    def load_signal(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл IQ-сигнала",
            str(Path.cwd()),
            "JSON-файлы (*.json)",
        )

        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if "signal" not in data:
                raise ValueError(
                    "В JSON отсутствует поле signal."
                )

            signal = np.asarray(
                data["signal"],
                dtype=np.float32,
            )

            if signal.shape != (2, 128):
                raise ValueError(
                    "Для классификации нейросетью "
                    "ожидается сигнал размером 2 × 128."
                )

            if not np.isfinite(signal).all():
                raise ValueError(
                    "Сигнал содержит NaN или бесконечные значения."
                )

            self.signal = signal
            self.file_path = file_path

            self.file_label.setText(Path(file_path).name)
            self.analyze_button.setEnabled(
                self.predictor is not None
            )

            self.plot.plot_signal(signal)

            # Сбрасываем старые результаты
            self.class_value.setText("—")
            self.confidence_value.setText("—")
            self.model_value.setText("—")

            for value_label in self.feature_values.values():
                value_label.setText("—")

            for bar in self.probability_bars.values():
                bar.setValue(0)
                bar.setFormat("0.00%")

            self.status_label.setText(
                "Сигнал загружен. 128 IQ-отсчётов."
            )

        except Exception as error:
            QMessageBox.warning(
                self,
                "Ошибка загрузки",
                str(error),
            )

    def analyze_signal(self):
        if self.signal is None:
            return

        if self.predictor is None:
            QMessageBox.warning(
                self,
                "Ошибка",
                "Модель не загружена.",
            )
            return

        try:
            self.analyze_button.setEnabled(False)

            self.status_label.setText(
                "Выполняется анализ IQ-сигнала..."
            )

            QApplication.processEvents()

            # 1. Расчёт DSP-характеристик
            features = analyze_iq_features(self.signal)

            for key, value_label in self.feature_values.items():
                value = float(features[key])
                value_label.setText(f"{value:.8f}")

            self.backend_value.setText(
                f"DSP Backend: {features['backend']}"
            )

            # 2. Распознавание модуляции нейросетью
            result = self.predictor.predict(self.signal)

            self.class_value.setText(
                str(result["predicted_class"])
            )

            self.confidence_value.setText(
                f'{result["confidence"] * 100:.2f}%'
            )

            self.model_value.setText(
                str(result.get("model", "best_model_v2.pt"))
            )

            # 3. Вероятности классов
            probabilities = result["probabilities"]

            for class_name, bar in self.probability_bars.items():
                probability = float(
                    probabilities.get(class_name, 0.0)
                )

                probability = max(0.0, min(1.0, probability))

                bar.setValue(round(probability * 10000))
                bar.setFormat(
                    f"{probability * 100:.2f}%"
                )

            self.status_label.setText(
                "Анализ завершён. DSP + CNN."
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Ошибка анализа",
                str(error),
            )

            self.status_label.setText(
                "Не удалось выполнить анализ."
            )

        finally:
            self.analyze_button.setEnabled(
                self.signal is not None
                and self.predictor is not None
            )


def main():
    app = QApplication(sys.argv)

    window = RFSignalAnalyzerWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
