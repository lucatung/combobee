//! Typed ports and runtime payloads passed between workflow nodes.
//!
//! Every operator declares its input and output ports with [`PortDef`], and
//! [`Workflow::connect_ports`](crate::Workflow::connect_ports) checks compatibility when an edge is
//! created; [`Executor`](crate::Executor) passes [`Payload`] values between nodes. Downstream
//! operators receive only the processing image through [`Payload::as_image`], not the inspector
//! geometry and interactions an [`AnnotatedImage`] may also carry.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use combobee_vision::image::Image;
use combobee_vision::point_cloud::PointCloud;
use serde::{Deserialize, Serialize};

use crate::operator::LocalizedText;

/// The kind of data a port produces or accepts.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortType {
    /// A dense 2D image.
    Image,
    /// A 3D point cloud.
    PointCloud,
    /// A structured multi-row measurement table (blobs, contours, detections).
    Table,
    /// Named scalar measurements and pass/fail flags.
    Metrics,
    /// Accepts any payload type (used by generic inspection or export sinks).
    Any,
}

impl PortType {
    /// Whether an input port of type `self` accepts an output of type `source`.
    pub const fn accepts(self, source: Self) -> bool {
        matches!(self, Self::Any)
            || matches!(source, Self::Any)
            || matches!(
                (self, source),
                (Self::Image, Self::Image)
                    | (Self::PointCloud, Self::PointCloud)
                    | (Self::Table, Self::Table)
                    | (Self::Metrics, Self::Metrics)
            )
    }

    /// The lowercase identifier used in schemas and serialized descriptions.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::PointCloud => "point_cloud",
            Self::Table => "table",
            Self::Metrics => "metrics",
            Self::Any => "any",
        }
    }

    /// The display label shown in the interface.
    pub const fn title(self) -> LocalizedText {
        match self {
            Self::Image => LocalizedText::new("Image", "图像"),
            Self::PointCloud => LocalizedText::new("Point Cloud", "点云"),
            Self::Table => LocalizedText::new("Table", "表格"),
            Self::Metrics => LocalizedText::new("Metrics", "指标"),
            Self::Any => LocalizedText::new("Any", "任意类型"),
        }
    }
}

impl fmt::Display for PortType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.title().english)
    }
}

/// The static description of one input or output port on an [`Operator`](crate::Operator).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortDef {
    pub name: &'static str,
    /// The display text in each supported interface language.
    pub label: LocalizedText,
    pub kind: PortType,
}

impl PortDef {
    /// A port whose stable identifier is `name`, whose display text is `english` and `chinese`,
    /// and whose payload type is `kind`.
    pub const fn new(
        name: &'static str,
        english: &'static str,
        chinese: &'static str,
        kind: PortType,
    ) -> Self {
        Self {
            name,
            label: LocalizedText::new(english, chinese),
            kind,
        }
    }
}

/// One scalar value stored in [`Metrics`] or a [`Table`] cell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetricValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl fmt::Display for MetricValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(value) => write!(f, "{value}"),
            Self::Int(value) => write!(f, "{value}"),
            Self::Float(value) => {
                if value.abs() >= 1000.0 || (value.abs() > 0.0 && value.abs() < 1e-3) {
                    write!(f, "{value:.4e}")
                } else {
                    write!(f, "{value:.4}")
                }
            }
            Self::Text(value) => f.write_str(value),
        }
    }
}

/// Named scalar measurements, summary statistics, or pass/fail flags produced by a node.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    entries: BTreeMap<String, MetricValue>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, value: MetricValue) {
        self.entries.insert(name.into(), value);
    }

    pub fn get(&self, name: &str) -> Option<&MetricValue> {
        self.entries.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &MetricValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A multi-row measurement table with named columns, such as blob features or detections.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Table {
    columns: Vec<String>,
    rows: Vec<Vec<MetricValue>>,
}

impl Table {
    pub fn new(columns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            columns: columns.into_iter().map(Into::into).collect(),
            rows: Vec::new(),
        }
    }

    /// Appends a row whose length matches [`columns`](Self::columns).
    ///
    /// # Panics
    ///
    /// Panics when `row.len() != self.columns.len()`.
    pub fn push_row(&mut self, row: Vec<MetricValue>) {
        assert_eq!(
            row.len(),
            self.columns.len(),
            "table row length must match column count"
        );
        self.rows.push(row);
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn rows(&self) -> &[Vec<MetricValue>] {
        &self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Presentation-only geometry over an image.
///
/// Coordinates are in image pixels. Operators may attach annotations to an image output without
/// changing its pixels or affecting downstream image processing.
#[derive(Clone, Debug, PartialEq)]
pub enum ImageAnnotationShape {
    /// A single image-pixel point `[x, y]`.
    Point([f64; 2]),
    /// One line segment with two image-pixel endpoints.
    Line([[f64; 2]; 2]),
    /// An open sequence of image-pixel points.
    Polyline(Vec<[f64; 2]>),
    /// A closed sequence of image-pixel points.
    Polygon(Vec<[f64; 2]>),
    /// A circle in image-pixel coordinates.
    Circle {
        /// Circle center `[x, y]`.
        center: [f64; 2],
        /// Circle radius in pixels.
        radius: f64,
    },
}

/// One labeled geometric overlay to display with an image in the inspector.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageAnnotation {
    /// Geometry rendered by the inspector.
    pub shape: ImageAnnotationShape,
    /// Optional text displayed near the geometry.
    pub label: Option<String>,
}

/// A parameter-backed interaction the inspector can offer over an image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageEdit {
    /// Drag a rectangle whose pixel bounds update four integer parameters.
    Rectangle {
        x_param: &'static str,
        y_param: &'static str,
        width_param: &'static str,
        height_param: &'static str,
    },
}

/// An image and optional inspector annotations.
///
/// `image` remains the only data consumed by image ports. The optional inspector image and
/// presentation metadata are ignored when the payload is passed to another image operator.
#[derive(Clone, Debug)]
pub struct AnnotatedImage {
    image: Arc<Image>,
    inspector_image: Option<Arc<Image>>,
    annotations: Arc<[ImageAnnotation]>,
    edit: Option<ImageEdit>,
}

impl AnnotatedImage {
    /// Pairs `image` with presentation-only annotations without changing its pixels.
    pub fn new(image: Arc<Image>, annotations: impl IntoIterator<Item = ImageAnnotation>) -> Self {
        Self {
            image,
            inspector_image: None,
            annotations: annotations.into_iter().collect(),
            edit: None,
        }
    }

    /// Uses a different, presentation-only image as the inspector's base layer.
    pub fn with_inspector_image(mut self, image: Arc<Image>) -> Self {
        self.inspector_image = Some(image);
        self
    }

    /// Adds a parameter-backed interaction to this payload's inspector view.
    pub fn with_edit(mut self, edit: ImageEdit) -> Self {
        self.edit = Some(edit);
        self
    }

    /// The image pixels consumed by downstream image operators.
    pub fn image(&self) -> &Arc<Image> {
        &self.image
    }

    /// The image displayed by an inspector, or the processing image when no override is present.
    pub fn inspector_image(&self) -> &Arc<Image> {
        self.inspector_image.as_ref().unwrap_or(&self.image)
    }

    /// The overlays available to image inspectors.
    pub fn annotations(&self) -> &[ImageAnnotation] {
        &self.annotations
    }

    /// The interaction offered by the image inspector, if any.
    pub fn edit(&self) -> Option<ImageEdit> {
        self.edit
    }
}

/// A runtime value flowing across a workflow connection.
#[derive(Clone, Debug)]
pub enum Payload {
    Image(Arc<Image>),
    AnnotatedImage(Arc<AnnotatedImage>),
    PointCloud(Arc<PointCloud>),
    Table(Arc<Table>),
    Metrics(Arc<Metrics>),
}

impl Payload {
    pub fn kind(&self) -> PortType {
        match self {
            Self::Image(_) | Self::AnnotatedImage(_) => PortType::Image,
            Self::PointCloud(_) => PortType::PointCloud,
            Self::Table(_) => PortType::Table,
            Self::Metrics(_) => PortType::Metrics,
        }
    }

    pub fn as_image(&self) -> Option<&Arc<Image>> {
        match self {
            Self::Image(image) => Some(image),
            Self::AnnotatedImage(image) => Some(image.image()),
            _ => None,
        }
    }

    /// Returns the presentation-only annotations for an annotated image, or an empty slice.
    pub fn image_annotations(&self) -> &[ImageAnnotation] {
        match self {
            Self::AnnotatedImage(image) => image.annotations(),
            _ => &[],
        }
    }

    /// Returns the inspector interaction carried by an annotated image, if any.
    pub fn image_edit(&self) -> Option<ImageEdit> {
        match self {
            Self::AnnotatedImage(image) => image.edit(),
            _ => None,
        }
    }

    pub fn as_point_cloud(&self) -> Option<&Arc<PointCloud>> {
        match self {
            Self::PointCloud(cloud) => Some(cloud),
            _ => None,
        }
    }

    pub fn as_table(&self) -> Option<&Arc<Table>> {
        match self {
            Self::Table(table) => Some(table),
            _ => None,
        }
    }

    pub fn as_metrics(&self) -> Option<&Arc<Metrics>> {
        match self {
            Self::Metrics(metrics) => Some(metrics),
            _ => None,
        }
    }

    /// A short human-readable description of the payload's shape.
    pub fn summary(&self) -> String {
        match self {
            Self::Image(image) => image_summary(image),
            Self::AnnotatedImage(image) => image_summary(image.image()),
            Self::PointCloud(cloud) => {
                let mut parts = vec![format!("{} pts", cloud.len())];
                if cloud.colors.is_some() {
                    parts.push("RGB".into());
                }
                if cloud.normals.is_some() {
                    parts.push("normals".into());
                }
                if cloud.intensities.is_some() {
                    parts.push("intensity".into());
                }
                parts.join(" · ")
            }
            Self::Table(table) => format!(
                "{} row{} × {} col{}",
                table.rows().len(),
                if table.rows().len() == 1 { "" } else { "s" },
                table.columns().len(),
                if table.columns().len() == 1 { "" } else { "s" },
            ),
            Self::Metrics(metrics) => format!(
                "{} metric{}",
                metrics.len(),
                if metrics.len() == 1 { "" } else { "s" },
            ),
        }
    }
}

fn image_summary(image: &Image) -> String {
    format!(
        "{}×{} · {}ch {}",
        image.width(),
        image.height(),
        image.channels(),
        format!("{:?}", image.sample_type()).to_lowercase()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_type_compatibility_enforces_exact_match_except_any() {
        assert!(PortType::Image.accepts(PortType::Image));
        assert!(PortType::PointCloud.accepts(PortType::PointCloud));
        assert!(!PortType::Image.accepts(PortType::PointCloud));
        assert!(!PortType::Metrics.accepts(PortType::Table));
        assert!(PortType::Any.accepts(PortType::Image));
        assert!(PortType::Any.accepts(PortType::PointCloud));
        assert!(PortType::Image.accepts(PortType::Any));
    }

    #[test]
    fn metrics_and_table_summaries_describe_their_contents() {
        let mut metrics = Metrics::new();
        metrics.insert("ok", MetricValue::Bool(true));
        metrics.insert("mean", MetricValue::Float(128.5));
        assert_eq!(Payload::Metrics(Arc::new(metrics)).summary(), "2 metrics");

        let mut table = Table::new(["id", "area"]);
        table.push_row(vec![MetricValue::Int(1), MetricValue::Float(42.0)]);
        assert_eq!(Payload::Table(Arc::new(table)).summary(), "1 row × 2 cols");
    }

    #[test]
    fn annotated_image_remains_an_image_payload() {
        let image = Arc::new(Image::new(2, 1, 1, vec![10u8, 20]).unwrap());
        let annotated = Payload::AnnotatedImage(Arc::new(AnnotatedImage::new(
            Arc::clone(&image),
            [ImageAnnotation {
                shape: ImageAnnotationShape::Point([1.0, 0.0]),
                label: Some("peak".into()),
            }],
        )));

        assert_eq!(annotated.kind(), PortType::Image);
        assert!(Arc::ptr_eq(annotated.as_image().unwrap(), &image));
        assert_eq!(annotated.image_annotations().len(), 1);
        assert_eq!(annotated.summary(), "2×1 · 1ch u8");
    }

    #[test]
    fn annotated_image_keeps_inspector_metadata_separate_from_pixels() {
        let processing = Arc::new(Image::new(1, 1, 1, vec![8u8]).unwrap());
        let preview = Arc::new(Image::new(4, 3, 1, vec![0u8; 12]).unwrap());
        let edit = ImageEdit::Rectangle {
            x_param: "left",
            y_param: "top",
            width_param: "size_x",
            height_param: "size_y",
        };
        let annotated = AnnotatedImage::new(processing.clone(), [])
            .with_inspector_image(preview.clone())
            .with_edit(edit);

        assert!(Arc::ptr_eq(annotated.image(), &processing));
        assert!(Arc::ptr_eq(annotated.inspector_image(), &preview));
        assert_eq!(annotated.edit(), Some(edit));

        let payload = Payload::AnnotatedImage(Arc::new(annotated));
        assert!(Arc::ptr_eq(payload.as_image().unwrap(), &processing));
        assert_eq!(payload.image_edit(), Some(edit));
    }
}
