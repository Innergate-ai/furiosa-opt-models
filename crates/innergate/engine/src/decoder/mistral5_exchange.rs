//! What adding up two chips' halves of a sum costs inside one launch (innergate, 2026-12-31, test only): the price of
//! NemoChonk's layers split over two chips, twice a block. Each chip sends its rows of 3,072 to the other and adds what
//! comes to its own, `K` times, each time what the one before made; `K = 0` is the launch without. In FP32, rounded once
//! at the end, or in BF16, rounded before the exchange and after the sum. Values are whole numbers, so that both are exact.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use rayon::prelude::*;
use std::io;

axes![Duo = 2, In = 3072, Side = 2, R32 = 32, R256 = 256];

type Element<R> = m![R / 8, In % 128];
type Dm<D, R> = DmTensor<D, m![Duo], m![1 # 2], m![R % 8, In / 128 # 32], Element<R>>;
type Rows<R> = HbmTensor<bf16, m![Duo], m![R, In]>;

fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

macro_rules! again {
    ($device:ident, $x:ident, $R:ident, $D:ident,) => {};
    ($device:ident, $x:ident, $R:ident, f32, x $($rest:tt)*) => {
        let theirs: Dm<f32, $R> = $x.view().chip_shuffle([1, 0]).to_dm::<Element<$R>>(&mut $device.tdma);
        let $x: Dm<f32, $R> = $device
            .main
            .begin_interleaved::<Side, _, _, _, _, _>($x.view(), theirs.view())
            .fetch::<m![$R / 8, In % 128 / 8, Side], m![In % 8]>()
            .collect::<m![$R / 8, In % 128 / 8, Side], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Side, m![$R / 8, In % 128 / 8]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![In % 8]>()
            .commit();
        again!($device, $x, $R, f32, $($rest)*);
    };
    ($device:ident, $x:ident, $R:ident, bf16, x $($rest:tt)*) => {
        let theirs: Dm<bf16, $R> = $x.view().chip_shuffle([1, 0]).to_dm::<Element<$R>>(&mut $device.tdma);
        let $x: Dm<bf16, $R> = $device
            .main
            .begin_interleaved::<Side, _, _, _, _, _>($x.view(), theirs.view())
            .fetch::<m![$R / 8, In % 128 / 8, Side], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$R / 8, In % 128 / 8, Side], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Side, m![$R / 8, In % 128 / 8]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit();
        again!($device, $x, $R, bf16, $($rest)*);
    };
}

macro_rules! narrow {
    ($name:ident, $R:ident, $($n:tt)*) => {
        #[device(chip = 2)]
        pub fn $name(device: &mut Device, rows: &Rows<$R>, out: &mut Rows<$R>) {
            let x: Dm<bf16, $R> = rows.to_dm(&mut device.tdma);
            again!(device, x, $R, bf16, $($n)*);
            x.view().to_hbm_view(&mut device.tdma, out.view_mut());
        }
    };
}

macro_rules! wide {
    ($name:ident, $R:ident, $($n:tt)*) => {
        #[device(chip = 2)]
        pub fn $name(device: &mut Device, rows: &Rows<$R>, out: &mut Rows<$R>) {
            let x: Dm<bf16, $R> = rows.to_dm(&mut device.tdma);
            let x: Dm<f32, $R> = device
                .main
                .begin(x.view())
                .fetch::<m![$R / 8, In % 128 / 8], m![In % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![$R / 8, In % 128 / 8], m![In % 8]>()
                .commit_trim::<m![In % 8]>()
                .commit();
            again!(device, x, $R, f32, $($n)*);
            let x: Dm<bf16, $R> = device
                .main
                .begin(x.view())
                .fetch::<m![$R / 8, In % 128 / 8], m![In % 8]>()
                .collect::<m![$R / 8, In % 128 / 8], m![In % 8]>()
                .cast::<bf16, m![In % 8 # 16]>()
                .commit_trim::<m![In % 8]>()
                .commit();
            x.view().to_hbm_view(&mut device.tdma, out.view_mut());
        }
    };
}

narrow!(sum0_32, R32,);
narrow!(sum1_32, R32, x);
narrow!(sum5_32, R32, x x x x x);
narrow!(sum0_256, R256,);
narrow!(sum1_256, R256, x);
narrow!(sum5_256, R256, x x x x x);
wide!(wide0_32, R32,);
wide!(wide1_32, R32, x);
wide!(wide5_32, R32, x x x x x);
wide!(wide0_256, R256,);
wide!(wide1_256, R256, x);
wide!(wide5_256, R256, x x x x x);

/// Launches of each size queued back to back.
const LAUNCHES: usize = 200;

/// Values that differ from what they must be, and what one sum costs. Needs a device of two chips.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let mut report = Vec::new();
    macro_rules! size {
        ($R:ident, $form:literal, $(($k:literal, $f:ident)),*) => {{
            let rows = <$R as AxisName>::SIZE;
            let one = rows * In::SIZE;
            let value = |i: usize| ((i * 7 + i / In::SIZE * 13 + i / one * 5) % 7) as f32 - 3.0;
            let values: Vec<bf16> = (0..2 * one).into_par_iter().map(|i| bf16::from_f32(value(i))).collect();
            let input: Rows<$R> = HostTensor::<bf16, m![Duo, $R, In]>::from_vec(values).to_hbm(&mut device.pdma).await.map_err(other)?;
            let mut times = Vec::new();
            $({
                let empty = vec![bf16::from_f32(-999.0); 2 * one];
                let mut out: Rows<$R> = HostTensor::<bf16, m![Duo, $R, In]>::from_vec(empty).to_hbm(&mut device.pdma).await.map_err(other)?;
                launch($f, (&mut *device, &input, &mut out)).await.map_err(other)?;
                let started = std::time::Instant::now();
                let mut work = Vec::with_capacity(LAUNCHES);
                for _ in 0..LAUNCHES {
                    work.push(super::qwen4_arena::pending(launch($f, (&mut *device, &input, &mut out)).submit()));
                }
                for work in work {
                    work.await?;
                }
                times.push(started.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64);
                let got = out.to_host::<m![Duo, $R, In]>(&mut device.pdma).await.map_err(other)?.into_vec();
                let want = |i: usize| match $k {
                    0 => value(i),
                    k => (value(i % one) + value(i % one + one)) * (1 << (k - 1)) as f32,
                };
                let wrong = (0..2 * one).into_par_iter().filter(|&i| got[i].to_f32() != want(i)).count();
                report.push((format!("{} rows, {} sums {}: values that differ of {}", rows, $k, $form, 2 * one), wrong as f64));
            })*
            report.push((format!("{} rows {}: us of the launch without a sum", rows, $form), times[0]));
            report.push((format!("{} rows {}: us of the first sum", rows, $form), times[1] - times[0]));
            report.push((format!("{} rows {}: us of each sum after it", rows, $form), (times[2] - times[1]) / 4.0));
        }};
    }
    size!(R32, "BF16", (0, sum0_32), (1, sum1_32), (5, sum5_32));
    size!(R32, "FP32", (0, wide0_32), (1, wide1_32), (5, wide5_32));
    size!(R256, "BF16", (0, sum0_256), (1, sum1_256), (5, sum5_256));
    size!(R256, "FP32", (0, wide0_256), (1, wide1_256), (5, wide5_256));
    Ok(report)
}
