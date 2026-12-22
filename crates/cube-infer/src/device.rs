//! Where the models run: ONNX Runtime's execution provider, asked for by name or tried in order

use std::str::FromStr;

use anyhow::{Result, bail};

use crate::providers::{PROVIDERS, Provider};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
    DirectMl,
    /// Intel's OpenVINO on the processor, the integrated or discrete GPU, or the NPU
    OpenVinoCpu,
    OpenVinoGpu,
    OpenVinoNpu,
    /// AMD's MIGraphX on a ROCm GPU (Linux)
    MiGraphX,
    /// Apple's Core ML on a Mac: the processor, the GPU and the Neural Engine as it sees fit, the GPU with the
    /// processor, or the Neural Engine with the processor
    CoreMl,
    CoreMlGpu,
    CoreMlNeuralEngine,
}

/// What: every device and its name, in the table's order. Why: the names live in `providers.rs` with the rest of
/// each vendor, so a new vendor is one row. [Claude Sonnet 5.5, 2026-12-18]
fn devices() -> impl Iterator<Item = (Device, &'static str)> {
    PROVIDERS.iter().flat_map(|row| row.devices.iter().copied())
}

impl Device {
    /// The row of the table that runs this device
    pub fn provider(self) -> &'static Provider {
        PROVIDERS.iter().find(|row| row.devices.iter().any(|(d, _)| *d == self)).expect("every device is in a row")
    }

    pub fn name(self) -> &'static str {
        devices().find(|(d, _)| *d == self).map(|(_, n)| n).expect("every device has a name")
    }

    /// Every name `--device` takes
    pub fn names() -> String {
        devices().map(|(_, n)| n).collect::<Vec<_>>().join(", ")
    }

    /// The weights its vendor takes (the table's `fp16`)
    pub fn precision(self) -> Precision {
        if self.provider().fp16 { Precision::Fp16 } else { Precision::Fp32 }
    }
}

impl FromStr for Device {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match devices().find(|(_, n)| *n == s) {
            Some((device, _)) => Ok(device),
            None => bail!("unknown device {s:?}: {}", Device::names()),
        }
    }
}

/// The weights' precision: the models' "full" variant is fp16, their "lite" one fp32
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp16,
    Fp32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a device's name does not parse back to it, or a name `--device` lists is refused (MIGraphX
    /// included). [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn every_device_name_parses_back() {
        for (device, name) in devices() {
            assert_eq!(device.name(), name);
            assert_eq!(name.parse::<Device>().unwrap(), device);
            assert!(Device::names().contains(name));
        }
        assert_eq!("migraphx".parse::<Device>().unwrap(), Device::MiGraphX);
        let unknown = "tpu".parse::<Device>().unwrap_err().to_string();
        assert!(unknown.contains("unknown device") && unknown.contains("migraphx"), "{unknown}");
    }

    /// Breaks if MIGraphX is given fp16 weights: it converts the fp32 model itself, and the fp16 files would not
    /// load. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn only_cuda_and_directml_take_fp16_weights() {
        for (device, _) in devices() {
            let wanted = if matches!(device, Device::Cuda | Device::DirectMl) { Precision::Fp16 } else { Precision::Fp32 };
            assert_eq!(device.precision(), wanted, "{device:?}");
        }
    }
}
