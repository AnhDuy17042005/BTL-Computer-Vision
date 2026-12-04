"""Giao diện chọn model XML, nhận dạng biển số và xem ảnh trung gian.

Chạy từ thư mục gốc project bằng: pixi run gui
"""

import json
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.pipeline import PlatePipeline, read_image


ROOT = Path(__file__).resolve().parents[1]

STATUS_TEXT = {
    "ok": "Đã xử lý nhận dạng",
    "no_plate": "Chưa tìm được biển số",
    "no_characters": "Chưa tách được ký tự",
}


def format_plate_text(characters):
    """Trình bày theo dòng đã segment; chỉ thêm dấu, giữ nguyên ký tự OCR."""

    lines = {}
    for character in characters:
        lines.setdefault(character["line"], []).append(character["label"])

    texts = ["".join(lines[index]) for index in sorted(lines)]

    if not texts:
        return "—"

    if len(texts[0]) > 2:
        texts[0] = texts[0][:2] + "-" + texts[0][2:]

    if len(texts) == 2 and len(texts[1]) == 5:
        texts[1] = texts[1][:3] + "." + texts[1][3:]

    return "\n".join(texts)


class ImageLabel(QLabel):
    """Hiển thị ảnh OpenCV và co ảnh giữ nguyên tỷ lệ."""

    def __init__(self, text="Chưa có ảnh"):
        super().__init__(text)

        self.source = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 180)
        self.setStyleSheet(
            "background: #edf1f5; color: #334155; "
            "border: 1px solid #cbd5e1;"
        )

    def set_image(self, image):
        """Chuyển ảnh xám/BGR thành QPixmap có bộ nhớ ảnh riêng."""

        self.source = None

        if image is None:
            self.clear()
            self.setText("Chưa có ảnh")
            return

        conversion = (
            cv2.COLOR_GRAY2RGB
            if image.ndim == 2
            else cv2.COLOR_BGR2RGB
        )

        rgb = cv2.cvtColor(image, conversion)
        height, width = rgb.shape[:2]

        qimage = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        )

        self.source = QPixmap.fromImage(qimage.copy())
        self.update_image()

    def update_image(self):
        if self.source is not None:
            self.setPixmap(
                self.source.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image()


class MainWindow(QMainWindow):
    """Quản lý ảnh nguồn, pipeline đã nạp và kết quả nhận dạng."""

    def __init__(self):
        super().__init__()

        self.pipeline = None
        self.image = None
        self.image_path = None
        self.result = None

        self.setWindowTitle("Nhận dạng biển số — HOG + SVM")
        self.resize(1200, 850)
        self.setMinimumSize(900, 650)

        self.build_ui()
        self.clear_result()

    def build_ui(self):
        """Tạo thanh thao tác, tab kết quả và tab ảnh trung gian."""

        container = QWidget()
        layout = QVBoxLayout(container)
        toolbar = QHBoxLayout()

        self.buttons = {}

        actions = [
            ("Chọn model", self.choose_model),
            ("Chọn ảnh", self.choose_image),
            ("Nhận dạng", self.run_recognition),
            ("Lưu kết quả", self.export_result),
        ]

        for title, handler in actions:
            button = QPushButton(title)
            button.clicked.connect(handler)
            toolbar.addWidget(button)
            self.buttons[title] = button

        toolbar.addWidget(QLabel("Biển số:"))

        self.line_count_box = QComboBox()
        self.line_count_box.addItem("1 dòng", 1)
        self.line_count_box.addItem("2 dòng", 2)
        self.line_count_box.setCurrentIndex(1)

        toolbar.addWidget(self.line_count_box)
        layout.addLayout(toolbar)

        self.model_label = QLabel("Chưa chọn model XML")
        self.file_label = QLabel("Chưa chọn ảnh")

        for label in (self.model_label, self.file_label):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(label)

        self.tabs = QTabWidget()
        result_tab = QWidget()
        result_layout = QVBoxLayout(result_tab)
        images = QHBoxLayout()

        self.original_label = ImageLabel("Ảnh xe")
        self.plate_label = ImageLabel("Ảnh biển số")

        images.addWidget(self.original_label, 2)
        images.addWidget(self.plate_label, 1)
        result_layout.addLayout(images, 1)

        self.plate_text = QLabel("Biển số: —")
        self.plate_text.setTextFormat(Qt.TextFormat.PlainText)
        self.plate_text.setStyleSheet(
            "font-size: 30px; font-weight: bold;"
        )

        self.details_label = QLabel()
        self.details_label.setWordWrap(True)

        result_layout.addWidget(self.plate_text)
        result_layout.addWidget(self.details_label)
        self.tabs.addTab(result_tab, "Kết quả")

        self.steps_scroll = QScrollArea()
        self.steps_scroll.setWidgetResizable(True)
        self.tabs.addTab(self.steps_scroll, "Các bước xử lý")

        layout.addWidget(self.tabs)
        self.setCentralWidget(container)

        self.line_count_box.currentIndexChanged.connect(
            lambda _: self.clear_result()
        )

    def update_buttons(self):
        """Chỉ bật nhận dạng khi đã có cả ảnh và model."""

        ready = self.image is not None and self.pipeline is not None
        self.buttons["Nhận dạng"].setEnabled(ready)
        self.buttons["Lưu kết quả"].setEnabled(
            self.result is not None
        )

    def clear_result(self):
        """Xóa kết quả cũ khi ảnh, model hoặc số dòng thay đổi."""

        self.result = None
        self.original_label.set_image(self.image)
        self.plate_label.set_image(None)
        self.plate_text.setText("Biển số: —")
        self.details_label.setText(
            "Chọn model, ảnh và số dòng rồi bấm Nhận dạng."
        )

        self.statusBar().clearMessage()
        self.show_steps()
        self.update_buttons()

    def choose_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn model",
            str(ROOT / "models"),
            "SVM (*.xml)",
        )

        if path:
            self.load_model(path)

    def load_model(self, path):
        """Nạp pipeline mới; chỉ thay model đang dùng khi nạp thành công."""

        # ---------------------------------------------------------------------
        try:
            pipeline = PlatePipeline(
                path,
                line_count=self.line_count_box.currentData(),
            )
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            QMessageBox.warning(
                self, "Không nạp được model", str(exc)
            )
            return
        # ---------------------------------------------------------------------

        self.pipeline = pipeline
        classes = pipeline.metadata.get("trained_characters", [])

        self.model_label.setText(
            f"Model: {pipeline.model_path.name} | "
            f"{len(classes)} lớp ký tự"
        )

        self.clear_result()

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh",
            str(ROOT / "data/images"),
            "Ảnh (*.jpg *.jpeg *.png *.bmp)",
        )

        if path:
            self.load_image(path)

    def load_image(self, path):
        # ---------------------------------------------------------------------
        try:
            image = read_image(path)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(
                self, "Không đọc được ảnh", str(exc)
            )
            return
        # ---------------------------------------------------------------------

        self.image = image
        self.image_path = Path(path)
        self.file_label.setText(f"Ảnh: {self.image_path.name}")

        self.clear_result()
        self.tabs.setCurrentIndex(0)

    def run_recognition(self):
        # ---------------------------------------------------------------------
        if self.pipeline is None or self.image is None:
            return
        # ---------------------------------------------------------------------

        self.clear_result()
        self.pipeline.line_count = self.line_count_box.currentData()

        # ---------------------------------------------------------------------
        try:
            result = self.pipeline.process(self.image)
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            QMessageBox.warning(
                self, "Không xử lý được ảnh", str(exc)
            )
            return
        # ---------------------------------------------------------------------

        self.result = result
        self.original_label.set_image(
            result["debug"].get("detection", self.image)
        )
        self.plate_label.set_image(result["plate"])

        text = format_plate_text(result["characters"])
        self.plate_text.setText(f"Biển số:\n{text}")
        self.details_label.setText(
            f"{STATUS_TEXT[result['status']]}\n"
            f"Ký tự: {len(result['characters'])} | "
            f"Thời gian: {result['elapsed_ms']:.2f} ms | "
            f"Bbox: {result['bbox']}"
        )

        self.show_steps()
        self.update_buttons()
        self.tabs.setCurrentIndex(0)

    def show_steps(self):
        """Hiển thị debug và các crop ký tự trong lưới ba cột."""

        old = self.steps_scroll.takeWidget()
        if old is not None:
            old.deleteLater()

        container = QWidget()
        layout = QGridLayout(container)
        images = {}

        if self.result is not None:
            images.update(self.result["debug"])

            for index, character in enumerate(
                self.result["characters"]
            ):
                name = f"Ký tự {index + 1}: {character['label']}"
                images[name] = character["image"]

        items = [
            (name, image)
            for name, image in images.items()
            if image is not None
        ]

        for index, (name, image) in enumerate(items):
            tile = QWidget()
            tile_layout = QVBoxLayout(tile)
            tile_layout.addWidget(QLabel(name))

            preview = ImageLabel()
            preview.set_image(image)
            tile_layout.addWidget(preview)

            layout.addWidget(tile, index // 3, index % 3)

        if not items:
            layout.addWidget(
                QLabel("Chạy nhận dạng để xem các bước xử lý."),
                0,
                0,
            )

        self.steps_scroll.setWidget(container)

    def export_result(self):
        """Lưu thông tin JSON, ảnh detection và ảnh biển đã hiệu chỉnh."""

        # ---------------------------------------------------------------------
        if self.result is None:
            return
        # ---------------------------------------------------------------------

        directory = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục lưu", str(ROOT)
        )

        if not directory:
            return

        destination = (
            Path(directory) / f"{self.image_path.stem}_result"
        )

        summary = {
            "image": str(self.image_path),
            "model": str(self.pipeline.model_path),
            "line_count": self.line_count_box.currentData(),
            "status": self.result["status"],
            "text": self.result["text"],
            "display_text": format_plate_text(self.result["characters"]),
            "bbox": self.result["bbox"],
            "class_ids": self.result["class_ids"],
            "elapsed_ms": self.result["elapsed_ms"],
        }

        # ---------------------------------------------------------------------
        try:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "result.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            preview = self.result["debug"].get(
                "detection", self.image
            )
            cv2.imwrite(str(destination / "detection.png"), preview)

            plate_path = destination / "plate.png"
            if self.result["plate"] is not None:
                cv2.imwrite(str(plate_path), self.result["plate"])
            else:
                # Không giữ ảnh biển của lần xuất cũ khi lần này không có biển.
                plate_path.unlink(missing_ok=True)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(
                self, "Không lưu được kết quả", str(exc)
            )
            return
        # ---------------------------------------------------------------------

        self.statusBar().showMessage(f"Đã lưu: {destination}")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
