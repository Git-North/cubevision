//! Where the models run: ONNX Runtime's execution provider, asked for by name or tried in order

use std::str::FromStr;

use anyhow::{Result, bail};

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
}

const DEVICES: [(Device, &str); 7] = [
    (Device::Cpu, "cpu"),
    (Device::Cuda, "cuda"),
    (Device::DirectMl, "directml"),
    (Device::OpenVinoCpu, "openvino-cpu"),
    (Device::OpenVinoGpu, "openvino-gpu"),
    (Device::OpenVinoNpu, "openvino-npu"),
    (Device::MiGraphX, "migraphx"),
];

/// The devices tried, in this order, when none is asked for: the first that runs the models is kept. The
/// ONNX Runtime library loaded offers one GPU engine at most, so this finds it; the processor comes last.
pub const AUTO: [Device; 5] = [Device::Cuda, Device::DirectMl, Device::MiGraphX, Device::OpenVinoGpu, Device::Cpu];

impl Device {
    pub fn name(self) -> &'static str {
        DEVICES.iter().find(|(d, _)| *d == self).map(|(_, n)| *n).unwrap()
    }

    /// Every name `--device` takes
    pub fn names() -> String {
        DEVICES.map(|(_, n)| n).join(", ")
    }

    /// fp16 models for CUDA and DirectML; fp32 elsewhere: OpenVINO runs a GPU or an NPU in fp16 by itself from
    /// the fp32 model (its GPU plugin does not compile every fp16 conversion of the reader). The same network.
    pub fn precision(self) -> Precision {
        if matches!(self, Device::Cuda | Device::DirectMl) { Precision::Fp16 } else { Precision::Fp32 }
    }
}

impl FromStr for Device {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match DEVICES.iter().find(|(_, n)| *n == s) {
            Some((device, _)) => Ok(*device),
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
        for (device, name) in DEVICES {
            assert_eq!(device.name(), name);
            assert_eq!(name.parse::<Device>().unwrap(), device);
            assert!(Device::names().contains(name));
        }
        assert_eq!("migraphx".parse::<Device>().unwrap(), Device::MiGraphX);
        let unknown = "tpu".parse::<Device>().unwrap_err().to_string();
        assert!(unknown.contains("unknown device") && unknown.contains("migraphx"), "{unknown}");
    }

    /// Breaks if the automatic order changes unseen: MIGraphX after CUDA and DirectML, before OpenVINO, the
    /// processor last, and each device once. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_automatic_order_ends_on_the_processor() {
        assert_eq!(AUTO, [Device::Cuda, Device::DirectMl, Device::MiGraphX, Device::OpenVinoGpu, Device::Cpu]);
        assert!(AUTO.iter().enumerate().all(|(i, d)| !AUTO[..i].contains(d)));
    }

    /// Breaks if MIGraphX is given fp16 weights: it converts the fp32 model itself, and the fp16 files would not
    /// load. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn only_cuda_and_directml_take_fp16_weights() {
        for (device, _) in DEVICES {
            let wanted = if matches!(device, Device::Cuda | Device::DirectMl) { Precision::Fp16 } else { Precision::Fp32 };
            assert_eq!(device.precision(), wanted, "{device:?}");
        }
    }
}
