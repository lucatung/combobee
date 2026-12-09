//! Builds capability schemas from Rust types, so a capability's input is defined once.
//!
//! Providers accept different subsets of JSON Schema, so the builder emits only a conservative
//! subset and refuses a type it cannot express instead of emitting a schema some provider would
//! reject later.

use std::fmt;

use schemars::generate::SchemaSettings;
use serde_json::{Map, Value as Json};

/// The `schemars` that [`schema_for`] uses, re-exported so callers derive `JsonSchema` with the same
/// version rather than adding their own copy.
pub use schemars::{self, JsonSchema};

/// Keywords that describe a schema without constraining a value. They are dropped.
const ANNOTATIONS: &[&str] = &[
    "$schema",
    "$comment",
    "title",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
];

/// Keywords that survive reduction. Anything else left after folding is refused rather than
/// forwarded, because providers would reject or ignore it differently.
const SUPPORTED: &[&str] = &[
    "type",
    "description",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "default",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "format",
];

/// A type that falls outside the portable subset, with the JSON pointer of the offending part.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaError {
    /// JSON pointer into the generated schema; `/` for the root.
    pub path: String,
    pub message: String,
}

impl SchemaError {
    fn new(path: &str, message: impl Into<String>) -> Self {
        Self {
            path: if path.is_empty() {
                "/".into()
            } else {
                path.into()
            },
            message: message.into(),
        }
    }
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "schema {}: {}", self.path, self.message)
    }
}

impl std::error::Error for SchemaError {}

/// The portable object schema for `T`. Fields that are `Option` or have a serde default are
/// optional.
///
/// Fails if `T` is not an object or uses anything outside the portable subset.
pub fn schema_for<T: JsonSchema>() -> Result<Json, SchemaError> {
    let mut settings = SchemaSettings::draft2020_12();
    // Inlining removes `$ref`/`$defs`, so any that remain after reduction mean a recursive type.
    settings.inline_subschemas = true;
    settings.meta_schema = None;
    let root = settings.into_generator().into_root_schema_for::<T>();
    let raw =
        serde_json::to_value(root).map_err(|error| SchemaError::new("", error.to_string()))?;
    let schema = reduce(raw, "")?;
    if schema.get("type") != Some(&Json::from("object")) {
        return Err(SchemaError::new(
            "",
            "a capability's input or output must be an object",
        ));
    }
    Ok(schema)
}

// Escapes `~` and `/` as RFC 6901 requires, so property names containing them stay unambiguous.
fn pointer(parent: &str, segment: &str) -> String {
    format!("{parent}/{}", segment.replace('~', "~0").replace('/', "~1"))
}

fn reduce(schema: Json, path: &str) -> Result<Json, SchemaError> {
    let Json::Object(mut object) = schema else {
        return Err(SchemaError::new(path, "expected a schema object"));
    };
    for key in ANNOTATIONS {
        object.remove(*key);
    }
    // The rewrites run before the allow-list check so the two harmless shapes (a `oneOf` of
    // constants, a nullable `type`) are gone by then, and only genuine unions are refused.
    fold_variants(&mut object, path)?;
    collapse_null(&mut object, path)?;
    // schemars tags numbers with formats such as `uint8`, which are not standard JSON Schema
    // formats and so are not portable.
    if object
        .get("type")
        .is_some_and(|kind| kind == "integer" || kind == "number")
    {
        object.remove("format");
    }
    if let Some(key) = object.keys().find(|key| !SUPPORTED.contains(&key.as_str())) {
        return Err(SchemaError::new(path, unsupported(key)));
    }
    // `additionalProperties` as anything but `false` is a schema for map values.
    if object
        .get("additionalProperties")
        .is_some_and(|value| value != &Json::Bool(false))
    {
        return Err(SchemaError::new(
            &pointer(path, "additionalProperties"),
            "maps and open objects are not supported",
        ));
    }
    if let Some(properties) = object.remove("properties") {
        let Json::Object(properties) = properties else {
            return Err(SchemaError::new(path, "properties must be an object"));
        };
        let mut reduced = Map::new();
        for (name, property) in properties {
            let at = pointer(&pointer(path, "properties"), &name);
            reduced.insert(name, reduce(property, &at)?);
        }
        object.insert("properties".into(), Json::Object(reduced));
    }
    if let Some(items) = object.remove("items") {
        object.insert("items".into(), reduce(items, &pointer(path, "items"))?);
    }
    Ok(Json::Object(object))
}

fn unsupported(key: &str) -> String {
    match key {
        "oneOf" | "anyOf" | "allOf" => {
            "unions and data-carrying enums are not supported; use a plain enum or separate capabilities"
                .into()
        }
        "$ref" | "$defs" => "recursive types are not supported".into(),
        "pattern" => "`pattern` is not portable because regular expression dialects differ".into(),
        other => format!("`{other}` is not part of the portable subset"),
    }
}

/// Documented enum variants come out of the generator as a `oneOf` of constants. Fold them into one
/// `enum`, and carry each variant's documentation into the description so the model still sees it.
fn fold_variants(object: &mut Map<String, Json>, path: &str) -> Result<(), SchemaError> {
    let Some(Json::Array(branches)) = object.get("oneOf") else {
        return Ok(());
    };
    let mut values = Vec::new();
    let mut notes = Vec::new();
    let mut kind = None;
    for branch in branches {
        if let Some(Json::Array(plain)) = branch.get("enum") {
            values.extend(plain.iter().cloned());
        } else if let Some(value) = branch.get("const") {
            if let Some(Json::String(note)) = branch.get("description") {
                let name = value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned);
                notes.push(format!("- {name}: {note}"));
            }
            values.push(value.clone());
        } else {
            // A branch that is not a constant carries data, so this is a real union.
            return Err(SchemaError::new(path, unsupported("oneOf")));
        }
        // Each constant branch repeats `type`; the folded enum needs it once.
        kind = kind.or_else(|| branch.get("type").cloned());
    }
    object.remove("oneOf");
    object.insert("enum".into(), Json::Array(values));
    if let Some(kind) = kind {
        object.entry("type").or_insert(kind);
    }
    if !notes.is_empty() {
        let mut description = match object.remove("description") {
            Some(Json::String(text)) => text,
            _ => String::new(),
        };
        if !description.is_empty() {
            description.push('\n');
        }
        description.push_str(&notes.join("\n"));
        object.insert("description".into(), Json::String(description));
    }
    Ok(())
}

/// A nullable type becomes its plain type. Optionality is already expressed by leaving the field
/// out of `required`, so a `null` is never needed to mean "absent".
fn collapse_null(object: &mut Map<String, Json>, path: &str) -> Result<(), SchemaError> {
    let Some(Json::Array(types)) = object.get("type") else {
        return Ok(());
    };
    let mut others = types.iter().filter(|kind| *kind != "null");
    match (others.next(), others.next()) {
        (Some(kind), None) => {
            let kind = kind.clone();
            object.insert("type".into(), kind);
            Ok(())
        }
        // Several non-null types (or only `null`) is a union in disguise.
        _ => Err(SchemaError::new(path, unsupported("anyOf"))),
    }
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};
    use serde_json::json;

    use super::*;

    #[derive(Deserialize, Serialize, JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Language {
        /// The default.
        English,
        French,
    }

    #[derive(Deserialize, Serialize, JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Mood {
        Calm,
        Excited,
    }

    #[derive(Deserialize, Serialize, JsonSchema)]
    struct Greet {
        /// Who to greet.
        #[schemars(length(min = 1, max = 64))]
        name: String,
        language: Language,
        mood: Mood,
        title: Option<String>,
        #[serde(default)]
        #[schemars(range(min = 1, max = 5))]
        repeat: u8,
        tags: Vec<String>,
    }

    #[test]
    fn a_struct_becomes_a_flat_object_schema() {
        let schema = schema_for::<Greet>().unwrap();

        assert_eq!(schema["type"], "object");
        assert_eq!(
            schema["required"],
            json!(["name", "language", "mood", "tags"])
        );
        let properties = &schema["properties"];
        assert_eq!(properties["name"]["type"], "string");
        assert_eq!(properties["name"]["minLength"], 1);
        assert_eq!(properties["name"]["maxLength"], 64);
        assert_eq!(properties["name"]["description"], "Who to greet.");
        assert_eq!(properties["title"]["type"], "string");
        assert_eq!(properties["mood"]["enum"], json!(["calm", "excited"]));
        assert_eq!(properties["tags"]["items"]["type"], "string");
        assert_eq!(properties["repeat"]["maximum"], 5);
        assert!(properties["repeat"].get("format").is_none());
        assert!(schema.get("$schema").is_none() && schema.get("$defs").is_none());
    }

    #[test]
    fn documented_variants_fold_into_an_enum_that_keeps_their_notes() {
        let schema = schema_for::<Greet>().unwrap();
        let language = &schema["properties"]["language"];

        let mut variants = language["enum"].as_array().unwrap().clone();
        variants.sort_by_key(|variant| variant.to_string());
        assert_eq!(variants, [json!("english"), json!("french")]);
        assert_eq!(language["type"], "string");
        assert!(language.get("oneOf").is_none());
        assert_eq!(language["description"], "- english: The default.");
    }

    #[test]
    fn the_result_registers_as_a_capability_schema() {
        use crate::capability::{CapabilityDescriptor, Catalogue};

        let schema = schema_for::<Greet>().unwrap();
        let mut catalogue = Catalogue::new();
        catalogue
            .register(CapabilityDescriptor {
                id: "test.greet".into(),
                version: "1".into(),
                description: "Greet.".into(),
                input_schema: schema,
                ..CapabilityDescriptor::default()
            })
            .unwrap();
    }

    fn rejection<T: JsonSchema>() -> SchemaError {
        schema_for::<T>().unwrap_err()
    }

    #[test]
    fn types_outside_the_subset_are_refused_with_their_location() {
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        enum Shape {
            Circle { radius: f64 },
            Square { side: f64 },
        }
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct HasUnion {
            shape: Shape,
        }
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct HasMap {
            extra: std::collections::BTreeMap<String, String>,
        }
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct HasPattern {
            #[schemars(regex(pattern = "^a+$"))]
            code: String,
        }
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct Tree {
            children: Vec<Tree>,
        }

        let union = rejection::<HasUnion>();
        assert_eq!(union.path, "/properties/shape");
        assert!(union.message.contains("unions"), "{union}");
        let map = rejection::<HasMap>();
        assert_eq!(map.path, "/properties/extra/additionalProperties");
        let pattern = rejection::<HasPattern>();
        assert_eq!(pattern.path, "/properties/code");
        assert!(pattern.message.contains("pattern"), "{pattern}");
        let tree = rejection::<Tree>();
        assert!(tree.message.contains("recursive"), "{tree}");
    }

    #[test]
    fn a_capability_input_must_be_an_object() {
        let error = rejection::<String>();
        assert!(error.message.contains("object"), "{error}");
    }
}
