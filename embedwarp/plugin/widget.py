from qtpy import QtWidgets, QtCore
from superqt import QLabeledSlider, QLabeledDoubleSlider

from .view import MODES
from ..model import load_embedwarp
from .annotator import AnnotatorView

MODE_LABELS = {
    "embedwarp": "EmbedWarp (predict the embeddings)",
    "resample": "Resample the embeddings",
    "encode": "Encode again (slow)",
}


class ViewWidget(QtWidgets.QWidget):
    """The napari widget that rotates and magnifies the view of a running micro-sam2 annotator.

    Start the annotator of micro-sam as usual and compute the embeddings there. Then choose a rotation and a
    magnification here: the image, the segmentations and the embeddings follow, and the annotator segments in
    the new view.
    """
    def __init__(self, napari_viewer):
        super().__init__()
        self.annotator_view = AnnotatorView(napari_viewer)
        self.model = None
        self.model_path = None

        self.form = layout = QtWidgets.QFormLayout(self)
        self.mode = QtWidgets.QComboBox()
        for mode in MODES:
            self.mode.addItem(MODE_LABELS[mode], mode)
        layout.addRow("Embeddings", self.mode)

        self.checkpoint = QtWidgets.QLineEdit()
        self.checkpoint.setPlaceholderText("Name of a released model or path to a checkpoint")
        browse = QtWidgets.QPushButton("Browse")
        browse.clicked.connect(self.browse_checkpoint)
        checkpoint_row = QtWidgets.QHBoxLayout()
        checkpoint_row.addWidget(self.checkpoint)
        checkpoint_row.addWidget(browse)
        layout.addRow("Model", checkpoint_row)

        self.angles = []
        for label in ("Rotation (z)", "Tilt (y)", "Tilt (x)"):
            angle = QLabeledSlider(QtCore.Qt.Orientation.Horizontal)
            angle.setRange(-180, 180)
            angle.setValue(0)
            angle.valueChanged.connect(self.preview_view)
            self.angles.append(angle)
            layout.addRow(label, angle)

        # The embeddings follow once the slider rests, the image follows every step.
        self.update_timer = QtCore.QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(300)
        self.update_timer.timeout.connect(self.apply_view)

        self.scale = QLabeledDoubleSlider(QtCore.Qt.Orientation.Horizontal)
        self.scale.setRange(0.25, 4.0)
        self.scale.setSingleStep(0.05)
        self.scale.setValue(1.0)
        self.scale.valueChanged.connect(self.preview_view)
        layout.addRow("Magnification", self.scale)

        apply_button = QtWidgets.QPushButton("Apply view")
        apply_button.clicked.connect(self.apply_view)
        reset_button = QtWidgets.QPushButton("Original view")
        reset_button.clicked.connect(self.reset_view)
        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(apply_button)
        button_row.addWidget(reset_button)
        layout.addRow(button_row)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addRow(self.status)
        self.show_tilts()

    def show_tilts(self):
        """Shows the tilts for a volume only: an image rotates in its plane."""
        try:
            state = self.annotator_view.get_state()
        except RuntimeError:
            return
        is_volume = "fpn" in state.image_embeddings
        for angle in self.angles[1:]:
            self.form.setRowVisible(angle, is_volume)

    def browse_checkpoint(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "EmbedWarp checkpoint", "", "Checkpoints (*.pt)")
        if path:
            self.checkpoint.setText(path)

    def get_model(self):
        path = self.checkpoint.text().strip()
        if not path:
            return None
        if path != self.model_path:
            self.model, self.model_path = load_embedwarp(path), path
        return self.model

    def set_view(self, angles, scale):
        self.show_tilts()
        mode = self.mode.currentData()
        try:
            self.annotator_view.set_view(angles, scale, mode, self.get_model() if mode == "embedwarp" else None)
        except (RuntimeError, ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self.status.setText(f"View: rotation {tuple(angles)} deg, magnification {scale:g}.")

    def get_angles(self):
        return [float(angle.value()) for angle in self.angles]

    def preview_view(self):
        self.show_tilts()
        try:
            self.annotator_view.preview(self.get_angles(), self.scale.value())
        except RuntimeError as error:
            self.status.setText(str(error))
            return
        self.update_timer.start()

    def apply_view(self):
        self.update_timer.stop()
        self.set_view(self.get_angles(), self.scale.value())

    def reset_view(self):
        self.update_timer.stop()
        for slider, value in [*((angle, 0) for angle in self.angles), (self.scale, 1.0)]:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self.set_view([0.0, 0.0, 0.0], 1.0)


def view_annotator(image, checkpoint_path=None, **annotator_kwargs):
    """Starts the annotator of micro-sam2 with the view widget docked next to it.

    Args:
        image: The image or volume.
        checkpoint_path: The name of a released EmbedWarp model, or the path to a checkpoint, for the
            'embedwarp' mode of the widget.
        annotator_kwargs: The arguments of `micro_sam.sam_annotator.annotator.annotator`.

    Returns:
        The napari viewer.
        The view widget.
    """
    from micro_sam.sam_annotator.annotator import annotator

    viewer = annotator(image, return_viewer=True, **annotator_kwargs)
    widget = ViewWidget(viewer)
    if checkpoint_path is not None:
        widget.checkpoint.setText(checkpoint_path)
    viewer.window.add_dock_widget(widget, name="EmbedWarp view")
    return viewer, widget
