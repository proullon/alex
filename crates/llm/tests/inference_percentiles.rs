#[derive(Clone, Copy, Debug)]
struct InferenceObservation {
    percentile: f64,
    gpu: &'static str,
    model: &'static str,
    num_ctx: u32,
    num_predict: u32,
    value: f64,
}

const OBSERVATIONS: &[InferenceObservation] = &[
    InferenceObservation {
        percentile: 0.50,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 512,
        value: 2.00,
    },
    InferenceObservation {
        percentile: 0.50,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 128,
        value: 1.95,
    },
    InferenceObservation {
        percentile: 0.50,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 32768,
        num_predict: 1024,
        value: 1.84,
    },
    InferenceObservation {
        percentile: 0.50,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 2048,
        value: 1.50,
    },
    InferenceObservation {
        percentile: 0.50,
        gpu: "16",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 512,
        value: 1.21,
    },
    InferenceObservation {
        percentile: 0.50,
        gpu: "16",
        model: "qwen3:8b",
        num_ctx: 2048,
        num_predict: 8,
        value: 1.00,
    },
    InferenceObservation {
        percentile: 0.50,
        gpu: "8",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 512,
        value: 0.215,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 62.4,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 65536,
        num_predict: 1024,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 61.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 1024,
        value: 115.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 1024,
        value: 15.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 2048,
        value: 28.8,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 2048,
        value: 102.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 128,
        value: 15.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 512,
        value: 13.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 30.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 32768,
        num_predict: 512,
        value: 31.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 4096,
        value: 7.81,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3.5:4b",
        num_ctx: 4096,
        num_predict: 512,
        value: 7.80,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 4096,
        num_predict: 512,
        value: 14.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 2048,
        value: 13.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 1024,
        value: 3.90,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3:1.7b",
        num_ctx: 8192,
        num_predict: 512,
        value: 12.4,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 512,
        value: 11.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 512,
        value: 10.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3:8b",
        num_ctx: 2048,
        num_predict: 8,
        value: 3.67,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 2048,
        value: 15.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3.5:4b",
        num_ctx: 4096,
        num_predict: 1024,
        value: 56.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 32768,
        num_predict: 1024,
        value: 19.99999999999998,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 1024,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3:1.7b",
        num_ctx: 8192,
        num_predict: 1024,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3:1.7b",
        num_ctx: 8192,
        num_predict: 2048,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 2048,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 2048,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 4096,
        value: 31.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:4b",
        num_ctx: 32768,
        num_predict: 1024,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 16384,
        num_predict: 2048,
        value: 31.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 16384,
        num_predict: 4096,
        value: 31.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 512,
        value: 24.399999999999984,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 512,
        value: 44.15852049428866,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 1024,
        value: 54.39999999999999,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 512,
        value: 15.520010566502116,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 512,
        value: 121.58404,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3.5:4b",
        num_ctx: 4096,
        num_predict: 512,
        value: 7.8,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 4096,
        num_predict: 1024,
        value: 15.997927380116943,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 1024,
        value: 3.902690192522205,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 62.4,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 65536,
        num_predict: 1024,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 61.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 1024,
        value: 115.19999999999999,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 1024,
        value: 15.230769230769234,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 2048,
        value: 28.799999999999997,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 2048,
        value: 102.39999999999998,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 128,
        value: 15.599999999999998,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "4",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 512,
        value: 13.6,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 30.0,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 32768,
        num_predict: 512,
        value: 31.2,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 8192,
        num_predict: 4096,
        value: 7.80538038504441,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 512,
        value: 15.457777777777777,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 2048,
        value: 62.4,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3.5:4b",
        num_ctx: 4096,
        num_predict: 512,
        value: 27.199999999999996,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "8",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 128,
        value: 15.630769230769229,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:4b",
        num_ctx: 8192,
        num_predict: 1024,
        value: 31.333333333333343,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "6",
        model: "qwen3:1.7b",
        num_ctx: 4096,
        num_predict: 1024,
        value: f64::NAN,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "127.0.0.1:11434",
        model: "qwen3.5:4b",
        num_ctx: 16384,
        num_predict: 512,
        value: 15.604773650606308,
    },
    InferenceObservation {
        percentile: 0.95,
        gpu: "16",
        model: "qwen3.5:9b",
        num_ctx: 4096,
        num_predict: 512,
        value: 23.19999999999999,
    },
];

const GIB: u64 = 1024 * 1024 * 1024;

fn required_ram_bytes(model: &str) -> u64 {
    match model {
        "qwen3.5:4b" => 3_400_000_000,
        "qwen3.5:9b" => 6_600_000_000,
        "qwen3:1.7b" => 1_400_000_000,
        "qwen3:8b" => 5_200_000_000,
        unknown => panic!("missing RAM estimate for model {unknown}"),
    }
}

#[derive(Clone, Copy, Debug)]
struct ModelArchitecture {
    /// Layers which materialise a traditional K/V cache. Qwen3.5 is hybrid
    /// (Gated DeltaNet + attention), so only its full-attention layers count.
    kv_layers: u32,
    kv_heads: u32,
    head_dim: u32,
    bytes_per_element: u32,
}

fn architecture(model: &str) -> ModelArchitecture {
    match model {
        // Qwen3.5's 32-layer hybrid architecture has eight full-attention
        // layers; the remaining layers use recurrent state instead of KV.
        "qwen3.5:4b" | "qwen3.5:9b" => ModelArchitecture {
            kv_layers: 8,
            kv_heads: 4,
            head_dim: 256,
            bytes_per_element: 2, // f16/bf16 KV cache
        },
        "qwen3:1.7b" => ModelArchitecture {
            kv_layers: 28,
            kv_heads: 8,
            head_dim: 128,
            bytes_per_element: 2,
        },
        "qwen3:8b" => ModelArchitecture {
            kv_layers: 36,
            kv_heads: 8,
            head_dim: 128,
            bytes_per_element: 2,
        },
        unknown => panic!("missing architecture for model {unknown}"),
    }
}

/// KV cache allocation per context token, including both K and V tensors.
fn ram_per_context_bytes(model: &str) -> u64 {
    let architecture = architecture(model);

    2_u64
        * u64::from(architecture.kv_layers)
        * u64::from(architecture.kv_heads)
        * u64::from(architecture.head_dim)
        * u64::from(architecture.bytes_per_element)
}

fn kv_cache_bytes(model: &str, num_ctx: u32) -> u64 {
    ram_per_context_bytes(model) * u64::from(num_ctx)
}

fn vram_ratio(gpu: &str, model: &str, num_ctx: u32) -> f64 {
    let vram_bytes = match gpu {
        "127.0.0.1:11434" => 16 * GIB,
        value => value
            .parse::<f64>()
            .map(|gib| (gib * GIB as f64) as u64)
            .unwrap_or_else(|_| panic!("missing VRAM value for GPU {value}")),
    };
    let required = required_ram_bytes(model) + kv_cache_bytes(model, num_ctx);
    vram_bytes as f64 / required as f64
}

fn pearson_correlation(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.len() < 2 {
        return None;
    }
    let mean_x = pairs.iter().map(|(x, _)| x).sum::<f64>() / pairs.len() as f64;
    let mean_y = pairs.iter().map(|(_, y)| y).sum::<f64>() / pairs.len() as f64;
    let mut covariance = 0.0;
    let mut variance_x = 0.0;
    let mut variance_y = 0.0;
    for (x, y) in pairs {
        let dx = x - mean_x;
        let dy = y - mean_y;
        covariance += dx * dy;
        variance_x += dx * dx;
        variance_y += dy * dy;
    }
    (variance_x > 0.0 && variance_y > 0.0).then(|| covariance / (variance_x * variance_y).sqrt())
}

#[test]
fn observations_are_present() {
    assert!(!OBSERVATIONS.is_empty());
}

#[test]
fn print_observations_by_inference_time_desc() {
    let mut observations = OBSERVATIONS.to_vec();
    observations.sort_by(|left, right| {
        right.value.partial_cmp(&left.value).unwrap_or_else(|| {
            if right.value.is_nan() {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        })
    });

    for observation in observations {
        println!(
            "p={:.2} gpu={} model={} required_ram_bytes={} ram_per_ctx_bytes={} kv_cache_bytes={} vram_ratio={:.3} num_ctx={} num_predict={} value={}",
            observation.percentile,
            observation.gpu,
            observation.model,
            required_ram_bytes(observation.model),
            ram_per_context_bytes(observation.model),
            kv_cache_bytes(observation.model, observation.num_ctx),
            vram_ratio(observation.gpu, observation.model, observation.num_ctx),
            observation.num_ctx,
            observation.num_predict,
            observation.value
        );
    }
}

#[test]
fn correlate_vram_ratio_with_p95() {
    let pairs: Vec<_> = OBSERVATIONS
        .iter()
        .filter(|observation| observation.percentile == 0.95 && observation.value.is_finite())
        .map(|observation| {
            (
                vram_ratio(observation.gpu, observation.model, observation.num_ctx),
                observation.value,
            )
        })
        .collect();

    println!(
        "p95 vram_ratio correlation: n={} pearson={:.4}",
        pairs.len(),
        pearson_correlation(&pairs).expect("enough p95 observations")
    );

    for model in ["qwen3.5:4b", "qwen3.5:9b", "qwen3:1.7b", "qwen3:8b"] {
        let model_pairs: Vec<_> = OBSERVATIONS
            .iter()
            .filter(|observation| {
                observation.percentile == 0.95
                    && observation.value.is_finite()
                    && observation.model == model
            })
            .map(|observation| {
                (
                    vram_ratio(observation.gpu, observation.model, observation.num_ctx),
                    observation.value,
                )
            })
            .collect();
        if let Some(correlation) = pearson_correlation(&model_pairs) {
            println!(
                "p95 vram_ratio correlation model={model}: n={} pearson={correlation:.4}",
                model_pairs.len()
            );
        }
    }
}
