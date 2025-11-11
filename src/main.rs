use std::path::Path;
use std::time::Instant;
use ndarray::{Axis, Ix3};
use ort::Error;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use tokenizers::Tokenizer;

fn main() -> ort::Result<()> {
    // Load ONNX model
    let mut model = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file("model/distilBERT.onnx")?;

    // Load tokenizer
    let tokenizer = Tokenizer::from_file(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model")
            .join("tokenizer.json"),
    )?;

    let inputs = vec!["I'm Gabriel, brother of Eduardo and I live in Mexico City, "];

    // Encode batch
    let encodings = tokenizer.encode_batch(inputs.clone(), false)
        .map_err(|e| Error::new(e.to_string()))?;

    let padded_token_length = encodings[0].len();

    // Prepare flattened input arrays
    let ids: Vec<i64> = encodings
        .iter()
        .flat_map(|e| e.get_ids().iter().map(|i| *i as i64))
        .collect();

    let mask: Vec<i64> = encodings
        .iter()
        .flat_map(|e| e.get_attention_mask().iter().map(|i| *i as i64))
        .collect();

    // TinyBERT uses token_type_ids (segment IDs). Always 0 for single sentence.
    // let type_ids: Vec<i64> = vec![0; inputs.len() * padded_token_length];

    // Convert input arrays to 2D tensors
    let a_ids = TensorRef::from_array_view(([inputs.len(), padded_token_length], &*ids))?;
    let a_mask = TensorRef::from_array_view(([inputs.len(), padded_token_length], &*mask))?;
    //let a_types = TensorRef::from_array_view(([inputs.len(), padded_token_length], &*type_ids))?;

    let start = Instant::now();
    // Run inference
    let outputs = model.run(ort::inputs![a_ids, a_mask])?;

    let elapsed = start.elapsed();
    println!("Inference took {} ms", elapsed.as_millis());

    // Output of TinyBERT-NER is [batch, seq_len, num_labels]
    let logits = outputs[0]
        .try_extract_array::<f32>()?
        .into_dimensionality::<Ix3>()
        .unwrap();

    // Decode token-level predictions
    for (i, sentence_logits) in logits.axis_iter(Axis(0)).enumerate() {
        let encoding = &encodings[i];

        println!("Sentence: '{}'", inputs[i]);
        println!("Tokens:");

        for (t, token_logits) in sentence_logits.axis_iter(Axis(0)).enumerate() {
            let token = encoding.get_tokens()[t].clone();

            // Find argmax label
            let (label_idx, _) = token_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();

            // Skip padding tokens
            if encoding.get_attention_mask()[t] == 0 {
                continue;
            }

            println!("  {:>12} → {}", token, label_idx);
        }
    }

    Ok(())
}
