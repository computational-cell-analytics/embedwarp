import os

from qtpy import QtWidgets, QtCore
from superqt import QLabeledSlider, QLabeledDoubleSlider

from ..model import load_embedwarp
from .annotator import MODEL_TYPE, AnnotatorView

# The released EmbedWarp models for micro-sam2, see `embedwarp.model.MODELS`.
MODEL_LABELS = {
    "embedwarp_lm_2d": "Light Microscopy (2D)",
    "embedwarp_lm_3d": "Light Microscopy (3D)",
    "embedwarp_em_3d": "Electron Microscopy (3D)",
}


def make_group():
    """A box with a form layout, for one section of the widget."""
    box = QtWidgets.QGroupBox()
    form = QtWidgets.QFormLayout(box)
    form.setContentsMargins(10, 10, 10, 10)
    form.setHorizontalSpacing(10)
    form.setVerticalSpacing(8)
    form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return box, form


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
        self.is_volume = None

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)

        model_box, model_form = make_group()
        self.model_choice = QtWidgets.QComboBox()
        self.model_choice.setPlaceholderText("Compute the embeddings first")
        self.model_choice.currentIndexChanged.connect(self.update_model)
        model_form.addRow("Model", self.model_choice)

        self.custom_weights = QtWidgets.QLineEdit()
        self.custom_weights.setPlaceholderText("Optional: your own checkpoint")
        self.custom_weights.editingFinished.connect(self.update_model)
        browse = QtWidgets.QPushButton("Browse")
        browse.clicked.connect(self.browse_checkpoint)
        weights_row = QtWidgets.QHBoxLayout()
        weights_row.setSpacing(6)
        weights_row.addWidget(self.custom_weights)
        weights_row.addWidget(browse)
        model_form.addRow("Custom Weights", weights_row)
        outer.addWidget(model_box)

        view_box, layout = make_group()
        self.form = layout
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

        reset_button = QtWidgets.QPushButton("Reset to Original View")
        reset_button.clicked.connect(self.reset_view)
        button_row = QtWidgets.QHBoxLayout()
        button_row.setContentsMargins(0, 6, 0, 0)
        button_row.addWidget(reset_button)
        layout.addRow(button_row)
        outer.addWidget(view_box)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setContentsMargins(4, 0, 4, 0)
        outer.addWidget(self.status)
        outer.addStretch(1)
        self.show_controls()

    def set_model_options(self, names):
        current = self.model_choice.currentData()
        self.model_choice.blockSignals(True)
        self.model_choice.clear()
        for name in names:
            self.model_choice.addItem(MODEL_LABELS[name], name)
        if current in names:
            self.model_choice.setCurrentIndex(self.model_choice.findData(current))
        self.model_choice.blockSignals(False)

    def update_model(self):
        """Applies the current view with another model; the original view does not use the model."""
        if any(angle.value() != 0 for angle in self.angles) or self.scale.value() != 1.0:
            self.apply_view()

    def select_model(self, checkpoint):
        """Selects a released model by its name, or else sets checkpoint as the custom weights."""
        index = self.model_choice.findData(checkpoint)
        if index >= 0:
            self.model_choice.setCurrentIndex(index)
        else:
            self.custom_weights.setText(str(checkpoint))

    def show_controls(self):
        """Shows the controls and models that fit the data: tilts for a volume, magnification for an image.

        An image rotates in its plane, and the EmbedWarp3d models are trained for rotations only.
        """
        try:
            state = self.annotator_view.get_state()
        except RuntimeError:
            return
        is_volume = "fpn" in state.image_embeddings
        if is_volume == self.is_volume:
            return
        self.is_volume = is_volume
        for angle in self.angles[1:]:
            self.form.setRowVisible(angle, is_volume)
        self.form.setRowVisible(self.scale, not is_volume)
        self.set_model_options([name for name in MODEL_LABELS if name.endswith("_3d") == is_volume])

    def browse_checkpoint(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "EmbedWarp checkpoint", "", "Checkpoints (*.pt)")
        if path:
            self.custom_weights.setText(path)
            self.update_model()

    def get_model(self):
        custom_weights = self.custom_weights.text().strip()
        # Names of released models are not accepted here: the dropdown holds the ones for micro-sam2.
        if custom_weights and not os.path.isfile(custom_weights):
            raise FileNotFoundError(f"The custom weights {custom_weights!r} are not a checkpoint file.")
        checkpoint = custom_weights or self.model_choice.currentData()
        if checkpoint is None:
            return None
        if checkpoint != self.model_path:
            self.model, self.model_path = load_embedwarp(checkpoint), checkpoint
        if self.is_volume is not None and (self.model.spatial_dims == 3) != self.is_volume:
            data = "a volume" if self.is_volume else "an image"
            raise ValueError(f"This is a {self.model.spatial_dims}d EmbedWarp model, which does not fit {data}.")
        return self.model

    def set_view(self, angles, scale):
        self.show_controls()
        try:
            self.annotator_view.set_view(angles, scale, model=self.get_model())
        except (RuntimeError, ValueError, OSError) as error:
            self.status.setText(str(error))
            self.restore_view()
            return
        self.status.setText(f"View: rotation {tuple(angles)} deg, magnification {scale:g}.")

    def get_angles(self):
        return [float(angle.value()) for angle in self.angles]

    def preview_view(self):
        self.show_controls()
        try:
            self.annotator_view.preview(self.get_angles(), self.scale.value())
        except RuntimeError as error:
            self.status.setText(str(error))
            return
        self.update_timer.start()

    def apply_view(self):
        self.update_timer.stop()
        self.set_view(self.get_angles(), self.scale.value())

    def set_sliders(self, angles, scale):
        for slider, value in [*zip(self.angles, angles), (self.scale, scale)]:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)

    def restore_view(self):
        """Shows the last view that was applied again, so that the image matches its embeddings."""
        angles, scale = self.annotator_view.transform
        self.set_sliders([round(angle) for angle in angles], scale)
        try:
            self.annotator_view.preview(angles, scale)
        except RuntimeError:
            pass

    def reset_view(self):
        self.update_timer.stop()
        self.set_sliders([0, 0, 0], 1.0)
        self.set_view([0.0, 0.0, 0.0], 1.0)


def view_annotator(image, checkpoint_path=None, **annotator_kwargs):
    """Starts the annotator of micro-sam2 with the view widget docked next to it, with the model EmbedWarp needs.

    Args:
        image: The image or volume.
        checkpoint_path: The name of a released EmbedWarp model, or the path to a checkpoint.
        annotator_kwargs: Further arguments of `micro_sam.sam_annotator.annotator.annotator`, except model_type.

    Returns:
        The napari viewer.
        The view widget.
    """
    from micro_sam.sam_annotator.annotator import annotator

    viewer = annotator(image, model_type=MODEL_TYPE, return_viewer=True, **annotator_kwargs)
    widget = ViewWidget(viewer)
    if checkpoint_path is not None:
        widget.select_model(checkpoint_path)
    viewer.window.add_dock_widget(widget, name="EmbedWarp")
    return viewer, widget
