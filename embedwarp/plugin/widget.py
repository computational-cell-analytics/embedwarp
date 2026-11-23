from qtpy import QtWidgets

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

        layout = QtWidgets.QFormLayout(self)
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
            angle = QtWidgets.QDoubleSpinBox()
            angle.setRange(-360.0, 360.0)
            angle.setSuffix(" deg")
            self.angles.append(angle)
            layout.addRow(label, angle)

        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setRange(0.25, 4.0)
        self.scale.setSingleStep(0.1)
        self.scale.setValue(1.0)
        layout.addRow("Magnification", self.scale)

        apply_button = QtWidgets.QPushButton("Apply view")
        apply_button.clicked.connect(self.apply_view)
        reset_button = QtWidgets.QPushButton("Original view")
        reset_button.clicked.connect(self.reset_view)
        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(apply_button)
        button_row.addWidget(reset_button)
        layout.addRow(button_row)

        self.status = QtWidgets.QLabel("The tilts apply to volumes only.")
        self.status.setWordWrap(True)
        layout.addRow(self.status)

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
        mode = self.mode.currentData()
        try:
            self.annotator_view.set_view(angles, scale, mode, self.get_model() if mode == "embedwarp" else None)
        except (RuntimeError, ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self.status.setText(f"View: rotation {tuple(angles)} deg, magnification {scale:g}.")

    def apply_view(self):
        self.set_view([angle.value() for angle in self.angles], self.scale.value())

    def reset_view(self):
        for angle in self.angles:
            angle.setValue(0.0)
        self.scale.setValue(1.0)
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
