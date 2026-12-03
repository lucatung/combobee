//! Out-of-box vision operations for the ComboBee platform.
//!
//! The crate is independent of `combobee-agent` and contains no runtime or network code, so the
//! platform application and external hosts can share it. [`vision2d`] and [`vision3d`] are also
//! re-exported at the crate root for convenience.

pub mod image;
pub mod io;
pub mod preview;
pub mod source;
pub mod vision2d;
pub mod vision3d;

pub use vision2d::{
    arith, blobs, calibration, color, edges, filters, geometry, metrology, morphology,
    template_match, threshold,
};
pub use vision3d::{
    convert as convert_3d, io as point_cloud_io, math as math3d, ops as cloud_ops, point_cloud,
};

#[cfg(test)]
mod testing;

#[cfg(test)]
mod tests {
    use crate::filters::{gaussian, median};
    use crate::image::{Image, SampleType};

    #[test]
    fn an_image_survives_a_filter_pipeline() {
        let mut image = Image::zeros(8, 8, 3, SampleType::U16).unwrap();
        for y in 2..6 {
            for x in 2..6 {
                image.set(x, y, 1, 40_000.0);
            }
        }

        let denoised = median(&image, 1).unwrap();
        let blurred = gaussian(&denoised, 1.5).unwrap();

        assert_eq!(blurred.width(), 8);
        assert_eq!(blurred.height(), 8);
        assert_eq!(blurred.channels(), 3);
        assert_eq!(blurred.sample_type(), SampleType::U16);
        assert!(blurred.get(4, 4, 1) > 0.0);
        assert!(blurred.get(4, 4, 1) < 40_000.0);
        assert_eq!(blurred.get(4, 4, 0), 0.0);
    }
}
