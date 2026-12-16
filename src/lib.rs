pub mod asr_candle_pt;
pub mod config;
pub mod silero_vad;
pub mod wavfrontend;

use core::fmt;
#[cfg(feature = "rknpu")]
use std::{
    fs::File,
    io::BufReader,
    sync::{Mutex, PoisonError},
};

use hf_hub::HFClientSync;
use hound::WavReader;
#[cfg(feature = "rknpu")]
use ndarray::Axis;
use ndarray::{s, ArrayView3};
#[cfg(feature = "rknpu")]
use ndarray::{Array2, Array3};
#[cfg(feature = "rknpu")]
use ndarray_npy::ReadNpyExt;
use regex::Regex;
#[cfg(feature = "rknpu")]
use rknn_rs::prelude::{Rknn, RknnTensorFormat, RknnTensorType};
use sentencepiece::SentencePieceProcessor;

use asr_candle_pt::CandlePtAsrSession;
use config::SenseVoiceConfig;
use silero_vad::{VadConfig, VadOutput, VadProcessor, CHUNK_SIZE};
use wavfrontend::{WavFrontend, WavFrontendConfig};

#[cfg(feature = "stream")]
use async_stream::stream;
#[cfg(feature = "stream")]
use futures::stream::Stream;
#[cfg(feature = "stream")]
use futures::StreamExt;

/// Represents supported languages for speech recognition.
///
/// This enum defines the languages supported by the `SenseVoiceSmall` model.
#[derive(Debug, Copy, Clone)]
pub enum SenseVoiceLanguage {
    /// English
    En,
    /// Chinese (Mandarin)
    Zh,
    /// Cantonese
    Yue,
    /// Japanese
    Ja,
    /// Korean
    Ko,
    /// No Speech / Silence
    NoSpeech,
}

/// Implementation of methods for `SenseVoiceLanguage`.
impl SenseVoiceLanguage {
    /// Converts a string to a `SenseVoiceLanguage` variant.
    ///
    /// This method parses a string (case-insensitive) and returns the corresponding language variant.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse (e.g., "en", "ZH").
    ///
    /// # Returns
    ///
    /// An `Option<SenseVoiceLanguage>` where `None` indicates an unrecognized language string.
    fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "en" => Some(SenseVoiceLanguage::En),
            "zh" => Some(SenseVoiceLanguage::Zh),
            "yue" => Some(SenseVoiceLanguage::Yue),
            "ja" => Some(SenseVoiceLanguage::Ja),
            "ko" => Some(SenseVoiceLanguage::Ko),
            "nospeech" => Some(SenseVoiceLanguage::NoSpeech),
            _ => None,
        }
    }
}

/// Represents possible emotions detected in speech.
///
/// This enum defines the emotional states that can be identified in audio segments.
#[derive(Debug, Copy, Clone)]
pub enum SenseVoiceEmo {
    /// Happy emotion
    Happy,
    /// Sad emotion
    Sad,
    /// Angry emotion
    Angry,
    /// Neutral emotion
    Neutral,
    /// Fearful emotion
    Fearful,
    /// Disgusted emotion
    Disgusted,
    /// Surprised emotion
    Surprised,
    /// Unknown emotion
    Unknown,
}

/// Implementation of methods for `SenseVoiceEmo`.
impl SenseVoiceEmo {
    /// Converts a string to a `SenseVoiceEmo` variant.
    ///
    /// This method parses a string (case-insensitive) and returns the corresponding emotion variant.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse (e.g., "HAPPY", "sad").
    ///
    /// # Returns
    ///
    /// An `Option<SenseVoiceEmo>` where `None` indicates an unrecognized emotion string.
    fn from_str(s: &str) -> Option<Self> {
        match s.to_uppercase().as_str() {
            "HAPPY" => Some(SenseVoiceEmo::Happy),
            "SAD" => Some(SenseVoiceEmo::Sad),
            "ANGRY" => Some(SenseVoiceEmo::Angry),
            "NEUTRAL" => Some(SenseVoiceEmo::Neutral),
            "FEARFUL" => Some(SenseVoiceEmo::Fearful),
            "DISGUSTED" => Some(SenseVoiceEmo::Disgusted),
            "SURPRISED" => Some(SenseVoiceEmo::Surprised),
            "EMO_UNKNOWN" => Some(SenseVoiceEmo::Unknown),
            _ => None,
        }
    }
}

/// Represents types of audio events detected in speech.
///
/// This enum defines the categories of events that can occur within audio segments.
#[derive(Debug, Copy, Clone)]
pub enum SenseVoiceEvent {
    /// Background music
    Bgm,
    /// Speech content
    Speech,
    /// Applause sound
    Applause,
    /// Laughter sound
    Laughter,
    /// Crying sound
    Cry,
    /// Sneezing sound
    Sneeze,
    /// Breathing sound
    Breath,
    /// Coughing sound
    Cough,
    /// Unknown event
    Unknown,
}

/// Implementation of methods for `SenseVoiceEvent`.
impl SenseVoiceEvent {
    /// Converts a string to a `SenseVoiceEvent` variant.
    ///
    /// This method parses a string (case-insensitive) and returns the corresponding event variant.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse (e.g., "BGM", "laughter").
    ///
    /// # Returns
    ///
    /// An `Option<SenseVoiceEvent>` where `None` indicates an unrecognized event string.
    fn from_str(s: &str) -> Option<Self> {
        match s.to_uppercase().as_str() {
            "BGM" => Some(SenseVoiceEvent::Bgm),
            "SPEECH" => Some(SenseVoiceEvent::Speech),
            "APPLAUSE" => Some(SenseVoiceEvent::Applause),
            "LAUGHTER" => Some(SenseVoiceEvent::Laughter),
            "CRY" => Some(SenseVoiceEvent::Cry),
            "SNEEZE" => Some(SenseVoiceEvent::Sneeze),
            "BREATH" => Some(SenseVoiceEvent::Breath),
            "COUGH" => Some(SenseVoiceEvent::Cough),
            "EVENT_UNK" => Some(SenseVoiceEvent::Unknown),
            _ => None,
        }
    }
}

/// Represents options for punctuation normalization in transcribed text.
///
/// This enum defines whether punctuation is included or excluded in the output text.
#[derive(Debug, Copy, Clone)]
pub enum SenseVoicePunctuationNormalization {
    /// Include punctuation in the text
    With,
    /// Exclude punctuation from the text
    Woitn,
}

/// Implementation of methods for `SenseVoicePunctuationNormalization`.
impl SenseVoicePunctuationNormalization {
    /// Converts a string to a `SenseVoicePunctuationNormalization` variant.
    ///
    /// This method parses a string (case-insensitive) and returns the corresponding normalization variant.
    ///
    /// # Arguments
    ///
    /// * `s` - The string to parse (e.g., "with", "WOITN").
    ///
    /// # Returns
    ///
    /// An `Option<SenseVoicePunctuationNormalization>` where `None` indicates an unrecognized normalization string.
    fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "with" => Some(SenseVoicePunctuationNormalization::With),
            "woitn" => Some(SenseVoicePunctuationNormalization::Woitn),
            _ => None,
        }
    }
}

/// Represents a segment of audio with its transcribed text and associated metadata.
///
/// This structure holds the transcription result of an audio segment, including timing, language, emotion, event, and normalization details.
#[derive(Debug)]
pub struct VoiceText {
    /// The language of the transcribed text.
    pub language: SenseVoiceLanguage,
    /// The detected emotion in the audio segment.
    pub emotion: SenseVoiceEmo,
    /// The type of audio event in the segment.
    pub event: SenseVoiceEvent,
    /// Indicates whether punctuation is included in the transcribed text.
    pub punctuation_normalization: SenseVoicePunctuationNormalization,
    /// The transcribed text of the audio segment.
    pub content: String,
}

/// Parses a string line into a `VoiceText` instance based on a specific format.
///
/// The expected format is: `<|language|><|emotion|><|event|><|punctuation|><content>`
///
/// # Arguments
///
/// * `line` - The string to parse (e.g., "<|zh|><|HAPPY|><|BGM|><|woitn|>Hello").
/// * `start_ms` - Start time of the segment in milliseconds.
/// * `end_ms` - End time of the segment in milliseconds.
///
/// # Returns
///
/// An `Option<VoiceText>` where `None` indicates parsing failure due to invalid format or unrecognized tags.
fn parse_line(line: &str) -> Option<VoiceText> {
    let re = Regex::new(r"^<\|(.*?)\|><\|(.*?)\|><\|(.*?)\|><\|(.*?)\|>(.*)$").unwrap();
    if let Some(caps) = re.captures(line) {
        let lang_str = &caps[1];
        let emo_str = &caps[2];
        let event_str = &caps[3];
        let punct_str = &caps[4];
        let content = &caps[5];

        let language = SenseVoiceLanguage::from_str(lang_str)?;
        let emotion = SenseVoiceEmo::from_str(emo_str)?;
        let event = SenseVoiceEvent::from_str(event_str)?;
        let punctuation_normalization = SenseVoicePunctuationNormalization::from_str(punct_str)?;

        Some(VoiceText {
            language,
            emotion,
            event,
            punctuation_normalization,
            content: content.to_string(),
        })
    } else {
        None
    }
}

/// Represents an error specific to the `SenseVoiceSmall` system.
///
/// This structure encapsulates error messages related to initialization, inference, or resource management.
#[derive(Debug)]
struct SenseVoiceSmallError {
    /// The error message describing the issue.
    message: String,
}

/// Implements `Display` trait for `SenseVoiceSmallError` to format error messages.
impl fmt::Display for SenseVoiceSmallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SenseVoiceSmallError: {}", self.message)
    }
}

/// Implements `Error` trait for `SenseVoiceSmallError` to integrate with Rust's error handling system.
impl std::error::Error for SenseVoiceSmallError {}

/// Implementation of methods for `SenseVoiceSmallError`.
impl SenseVoiceSmallError {
    /// Creates a new `SenseVoiceSmallError` instance with the given message.
    ///
    /// # Arguments
    ///
    /// * `message` - The error message to encapsulate.
    ///
    /// # Returns
    ///
    /// A new `SenseVoiceSmallError` instance.
    pub fn new(message: &str) -> Self {
        SenseVoiceSmallError {
            message: message.to_owned(),
        }
    }
}

/// Represents the core structure for the SenseVoiceSmall speech recognition system.
///
/// This structure manages components such as voice activity detection (VAD), automatic speech recognition (ASR),
/// and inference backends (RKNN or Candle) for processing audio data.
#[derive(Debug)]
pub struct SenseVoiceSmall {
    asr_frontend: WavFrontend,
    #[cfg(feature = "rknpu")]
    n_seq: usize,
    spp: SentencePieceProcessor,

    // RKNN specific fields.
    // rknn-rs 0.3 makes `Rknn` `Send` but not `Sync`, and every call that drives the
    // runtime takes `&mut self`. The mutex keeps `SenseVoiceSmall` shareable between
    // threads (`&self` inference) while only one thread at a time uses the NPU context.
    #[cfg(feature = "rknpu")]
    rknn: Option<Mutex<Rknn>>,
    #[cfg(feature = "rknpu")]
    embedding: Option<ndarray::Array2<f32>>,

    candle_pt_asr: Option<CandlePtAsrSession>,

    // VAD
    vad_config: VadConfig,
    // silero_vad used in stream, but for batch we instantiate a new one to avoid state issues or use this one if mutexed?
    // Let's keep a template or config. For stream we need stateful processor.
    // For batch `infer_vec`, we should create a fresh processor to avoid carrying state.
    // But `infer_stream` uses `silero_vad` field.
    #[cfg(feature = "stream")]
    silero_vad: VadProcessor,

    use_rknn: bool,
}

/// Implementation of methods for `SenseVoiceSmall`.
impl SenseVoiceSmall {
    /// Initializes a new `SenseVoiceSmall` instance.
    ///
    /// If the `rknpu` feature is enabled, it initializes the RKNN backend using the default RKNN model.
    /// Otherwise, it initializes the Candle backend using the official `model.pt`.
    ///
    /// # Arguments
    ///
    /// * `vadconfig` - Configuration for VAD (Silero VAD).
    ///
    /// # Errors
    ///
    /// Returns an error if model files cannot be loaded.
    pub fn init(vadconfig: VadConfig) -> Result<Self, Box<dyn std::error::Error>> {
        #[cfg(feature = "rknpu")]
        {
            // RKNN model: happyme531/SenseVoiceSmall-RKNN2
            let api = HFClientSync::new()?;
            let repo = api.model("happyme531", "SenseVoiceSmall-RKNN2");
            let get = |name: &str| repo.download_file().filename(name).send();

            // FSMN VAD files removed
            let embedding_path = get("embedding.npy")?;
            let rknn_path = get("sense-voice-encoder.rknn")?;
            let sentence_path = get("chn_jpn_yue_eng_ko_spectok.bpe.model")?;
            let am_path = get("am.mvn")?;

            let config = SenseVoiceConfig {
                model_path: rknn_path,
                tokenizer_path: sentence_path,
                cmvn_path: Some(am_path),
            };

            let embedding_file = File::open(embedding_path)?;
            let embedding_reader = BufReader::new(embedding_file);
            let embedding: Array2<f32> = Array2::read_npy(embedding_reader)?;
            assert_eq!(embedding.shape()[1], 560, "Embedding dimension must be 560");

            let rknn = Rknn::new(config.model_path)?;
            let spp = SentencePieceProcessor::open(config.tokenizer_path)?;

            let n_seq = 171;

            // vad_frontend removed

            let asr_frontend = WavFrontend::new(WavFrontendConfig {
                lfr_m: 7,
                cmvn_file: Some(
                    config
                        .cmvn_path
                        .as_ref()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_owned(),
                ),
                ..Default::default()
            })?;

            #[cfg(feature = "stream")]
            let silero_vad = VadProcessor::new(vadconfig)?;

            Ok(SenseVoiceSmall {
                asr_frontend,
                n_seq,
                spp,
                rknn: Some(Mutex::new(rknn)),
                embedding: Some(embedding),
                candle_pt_asr: None,
                vad_config: vadconfig,
                #[cfg(feature = "stream")]
                silero_vad,
                use_rknn: true,
            })
        }
        #[cfg(not(feature = "rknpu"))]
        {
            Self::init_official_model_pt(vadconfig)
        }
    }

    /// Initializes using official `FunAudioLLM/SenseVoiceSmall` assets (`model.pt` path).
    /// This uses the native Candle PT backend.
    pub fn init_official_model_pt(
        vadconfig: VadConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let api = HFClientSync::new()?;
        let repo = api.model("FunAudioLLM", "SenseVoiceSmall");
        let get = |name: &str| repo.download_file().filename(name).send();

        let config = SenseVoiceConfig {
            model_path: get("model.pt")?,
            tokenizer_path: get("chn_jpn_yue_eng_ko_spectok.bpe.model")?,
            cmvn_path: Some(get("am.mvn")?),
        };

        Self::init_with_config(config, vadconfig)
    }

    /// Initializes a new `SenseVoiceSmall` instance with custom configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - The configuration containing file paths.
    /// * `vadconfig` - Configuration for VAD.
    ///
    /// # Errors
    ///
    /// Returns an error if model files cannot be loaded.
    pub fn init_with_config(
        config: SenseVoiceConfig,
        vadconfig: VadConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        #[cfg(feature = "rknpu")]
        {
            // If rknpu feature is enabled, we check if it is an RKNN model
            let is_rknn_model = config
                .model_path
                .extension()
                .is_some_and(|ext| ext == "rknn");
            if is_rknn_model {
                return Err("Manual loading of RKNN models via init_with_config is not fully supported yet (missing embedding path). Use init() for default RKNN model.".into());
            }
        }

        let is_pt_model = config
            .model_path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("pt"))
            .unwrap_or(false);
        if !is_pt_model {
            return Err(std::io::Error::other(
                "Candle ASR now only supports official .pt model paths.",
            )
            .into());
        }
        let candle_pt_asr = Some(CandlePtAsrSession::new(&config.model_path)?);

        let spp = SentencePieceProcessor::open(&config.tokenizer_path)?;

        let asr_frontend = WavFrontend::new(WavFrontendConfig {
            lfr_m: 7,
            cmvn_file: config.cmvn_path.map(|p| p.to_string_lossy().to_string()),
            ..Default::default()
        })?;

        #[cfg(feature = "stream")]
        let silero_vad = VadProcessor::new(vadconfig)?;

        #[cfg(feature = "rknpu")]
        let n_seq = 0;

        Ok(SenseVoiceSmall {
            asr_frontend,
            #[cfg(feature = "rknpu")]
            n_seq,
            spp,
            #[cfg(feature = "rknpu")]
            rknn: None,
            #[cfg(feature = "rknpu")]
            embedding: None,
            candle_pt_asr,
            vad_config: vadconfig,
            #[cfg(feature = "stream")]
            silero_vad,
            use_rknn: false,
        })
    }

    /// Updates the silence notification threshold for VAD.
    /// If `ms` is Some, a NoSpeech event will be emitted once after `ms` milliseconds of continuous dropped audio (waiting state).
    #[cfg(feature = "stream")]
    pub fn set_vad_silence_notification(&mut self, ms: Option<u32>) {
        self.silero_vad.set_notify_silence_after_ms(ms);
    }

    /// Performs speech recognition on a vector of audio samples.
    pub fn infer_vec(
        &self,
        content: Vec<i16>,
        _sample_rate: u32, // Silero VAD config has sample_rate
    ) -> Result<Vec<VoiceText>, Box<dyn std::error::Error>> {
        // Use Silero VAD to segment audio
        let mut vad = VadProcessor::new(self.vad_config)?;
        let mut ret = Vec::new();

        let chunk_size = CHUNK_SIZE;
        // Pad content to multiple of chunk_size
        let mut padded_content = content.clone();
        let remainder = padded_content.len() % chunk_size;
        if remainder != 0 {
            padded_content.extend(std::iter::repeat_n(0, chunk_size - remainder));
        }

        for chunk in padded_content.chunks_exact(chunk_size) {
            let chunk_arr: &[i16; CHUNK_SIZE] = chunk.try_into()?;
            if let Some(output) = vad.process_chunk(chunk_arr) {
                match output {
                    VadOutput::Segment(segment) => {
                        let vt = self.recognition(&segment)?;
                        ret.push(vt);
                    }
                    VadOutput::SilenceNotification => {
                        // For batch infer, usually we don't need intermediate notifications,
                        // but if configured in vad_config, we respect it.
                        ret.push(VoiceText {
                            language: SenseVoiceLanguage::NoSpeech,
                            emotion: SenseVoiceEmo::Unknown,
                            event: SenseVoiceEvent::Unknown,
                            punctuation_normalization: SenseVoicePunctuationNormalization::Woitn,
                            content: String::new(),
                        });
                    }
                }
            }
        }

        if let Some(output) = vad.finish() {
            match output {
                VadOutput::Segment(segment) => {
                    let vt = self.recognition(&segment)?;
                    ret.push(vt);
                }
                VadOutput::SilenceNotification => {
                    // Should not happen in finish usually, but handle it
                    ret.push(VoiceText {
                        language: SenseVoiceLanguage::NoSpeech,
                        emotion: SenseVoiceEmo::Unknown,
                        event: SenseVoiceEvent::Unknown,
                        punctuation_normalization: SenseVoicePunctuationNormalization::Woitn,
                        content: String::new(),
                    });
                }
            }
        }

        Ok(ret)
    }

    pub fn recognition(&self, segment: &[i16]) -> Result<VoiceText, Box<dyn std::error::Error>> {
        // 提取特徵
        let audio_feats = self.asr_frontend.extract_features(segment)?;

        if self.use_rknn {
            #[cfg(feature = "rknpu")]
            {
                if let Some(rknn) = &self.rknn {
                    // 準備 RKNN 輸入
                    let input = self.prepare_rknn_input_advanced(&audio_feats, 0, false)?;
                    let asr_text = {
                        // A panic while the lock was held cannot leave the context half
                        // used for the next call: the input is set again before each run.
                        let mut rknn = rknn.lock().unwrap_or_else(PoisonError::into_inner);
                        rknn.input_set_slice(
                            0,
                            &input,
                            false,
                            RknnTensorType::Float32,
                            RknnTensorFormat::NCHW,
                        )?;
                        rknn.run()?;
                        // The output borrows the context, so decode it before unlocking.
                        let asr_output = rknn.outputs_get::<f32>()?;
                        self.decode_asr_output(&asr_output)?
                    };
                    return match parse_line(&asr_text) {
                        Some(vt) => Ok(vt),
                        None => Err(format!("Parse line failed, text is:{}, If u still get empty text, please check your vad config. This model only can infer 9 secs voice.", asr_text).into()),
                    };
                }
            }
            Err("RKNN is enabled but model is not initialized".into())
        } else {
            let seq_len = audio_feats.shape()[0] as i64;
            let candle_pt_asr = self
                .candle_pt_asr
                .as_ref()
                .ok_or_else(|| std::io::Error::other("Candle ASR session is not initialized"))?;
            let (output_data, output_shape) = candle_pt_asr.run(&audio_feats, seq_len, 0, 15)?;
            let asr_text = self.decode_onnx_output(&output_data, &output_shape)?;
            match parse_line(&asr_text) {
                Some(vt) => Ok(vt),
                None => Err(format!("Parse line failed, text is:{}", asr_text).into()),
            }
        }
    }

    #[cfg(feature = "stream")]
    pub fn infer_stream<'a, S>(
        &'a mut self,
        input_stream: S,
    ) -> impl Stream<Item = Result<VoiceText, Box<dyn std::error::Error>>> + 'a
    where
        S: Stream<Item = Vec<i16>> + Unpin + 'a,
    {
        stream! {
        let mut stream = input_stream;
        while let Some(chunk) = stream.next().await {
            // Ensure chunk is 512 samples. If stream provides different sizes, we might need buffering.
            // For now, assuming the stream provides correct chunks or we try to convert.
            // process_chunk expects &[i16; 512].
            if let Ok(chunk_arr) = chunk.as_slice().try_into() {
                if let Some(output) = self.silero_vad.process_chunk(chunk_arr) {
                    match output {
                        VadOutput::Segment(segment) => {
                            yield self.recognition(&segment);
                        },
                        VadOutput::SilenceNotification => {
                            yield Ok(VoiceText {
                                language: SenseVoiceLanguage::NoSpeech,
                                emotion: SenseVoiceEmo::Unknown,
                                event: SenseVoiceEvent::Unknown,
                                punctuation_normalization: SenseVoicePunctuationNormalization::Woitn,
                                content: String::new(),
                            });
                        }
                    }
                }
            } else {
                 // Handle mismatch size? For now ignore or log?
            }
        }
        if let Some(output) = self.silero_vad.finish() {
            match output {
                VadOutput::Segment(segment) => {
                    yield self.recognition(&segment);
                },
                VadOutput::SilenceNotification => {
                     yield Ok(VoiceText {
                        language: SenseVoiceLanguage::NoSpeech,
                        emotion: SenseVoiceEmo::Unknown,
                        event: SenseVoiceEvent::Unknown,
                        punctuation_normalization: SenseVoicePunctuationNormalization::Woitn,
                        content: String::new(),
                    });
                }
            }
        }
        }
    }

    /// Performs speech recognition on an audio file.
    pub fn infer_file<P: AsRef<std::path::Path>>(
        &self,
        wav_path: P,
    ) -> Result<Vec<VoiceText>, Box<dyn std::error::Error>> {
        let mut wav_reader = WavReader::open(wav_path)?;
        match wav_reader.spec().sample_rate {
            8000 => (),
            16000 => (),
            _ => {
                return Err(Box::new(SenseVoiceSmallError::new(
                    "Unsupported sample rate. Expect 8 kHz or 16 kHz.",
                )))
            }
        };
        if wav_reader.spec().sample_format != hound::SampleFormat::Int {
            return Err(Box::new(SenseVoiceSmallError::new(
                "Unsupported sample format. Expect Int.",
            )));
        }

        let content = wav_reader
            .samples()
            .filter_map(|x| x.ok())
            .collect::<Vec<i16>>();
        if content.is_empty() {
            return Err(Box::new(SenseVoiceSmallError::new(
                "content is empty, check your audio file",
            )));
        }

        self.infer_vec(content, wav_reader.spec().sample_rate)
    }

    /// Decodes RKNN output into a transcribed text string.
    #[cfg(feature = "rknpu")]
    fn decode_asr_output(&self, output: &[f32]) -> Result<String, Box<dyn std::error::Error>> {
        // 解析為 [1, n_vocab, n_seq]
        let n_vocab = self.spp.len();
        // RKNN n_seq is fixed 171
        let output_array = ArrayView3::from_shape((1, n_vocab, self.n_seq), output)?;

        // 在 n_vocab 維度（Axis(1)）上取 argmax
        let token_ids: Vec<i32> = output_array
            .axis_iter(Axis(2)) // 沿著 n_seq=171 維度迭代
            .map(|slice| {
                slice
                    .iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |(idx, max_val), (i, &val)| {
                        if val > max_val {
                            (i, val)
                        } else {
                            (idx, max_val)
                        }
                    })
                    .0 as i32 // 提取最大值的索引
            })
            .collect();

        self.ids_to_text(token_ids)
    }

    /// Helper to convert token IDs to text
    fn ids_to_text(&self, token_ids: Vec<i32>) -> Result<String, Box<dyn std::error::Error>> {
        // 移除連續重複的 token 和 blank_id=0
        let mut unique_ids = Vec::new();
        let mut prev_id = None;
        for &id in token_ids.iter() {
            if Some(id) != prev_id && id != 0 {
                unique_ids.push(id as u32);
                prev_id = Some(id);
            } else if Some(id) != prev_id {
                prev_id = Some(id);
            }
        }

        // 解碼為文本
        let decoded_text = self.spp.decode_piece_ids(&unique_ids)?;
        Ok(decoded_text)
    }

    /// Decodes ONNX output.
    fn decode_onnx_output(
        &self,
        output: &[f32],
        shape: &[i64],
    ) -> Result<String, Box<dyn std::error::Error>> {
        // Shape is likely [1, T, Vocab] or [1, Vocab, T].
        // If T is dynamic, we use it.
        // Assuming [1, T, Vocab] which is common for CTC/Frame-level outputs from generic inference.
        // But RKNN was [1, Vocab, T].
        // Let's assume standard SenseVoice ONNX matches pytorch output: [Batch, Time, Vocab].

        let batch_size = shape[0] as usize;
        if batch_size != 1 {
            return Err("Batch size must be 1".into());
        }

        // Guessing layout based on dimensions. Vocab size is ~25055.
        // If dim 1 is ~25000, then it is [B, V, T].
        // If dim 2 is ~25000, then it is [B, T, V].

        let n_vocab = self.spp.len(); // ~25055
        let dim1 = shape[1] as usize;
        let dim2 = shape[2] as usize;

        let output_array = ArrayView3::from_shape(
            (shape[0] as usize, shape[1] as usize, shape[2] as usize),
            output,
        )?;
        let mut token_ids = Vec::new();

        if dim1 == n_vocab {
            // [B, V, T] - iterate over T (dim 2)
            for t in 0..dim2 {
                // slice at time t: [1, V]
                let col = output_array.slice(s![0, .., t]);
                // argmax over V
                let (best_idx, _) = col.iter().enumerate().fold(
                    (0, f32::NEG_INFINITY),
                    |(acc_idx, acc_val), (i, &val)| {
                        if val > acc_val {
                            (i, val)
                        } else {
                            (acc_idx, acc_val)
                        }
                    },
                );
                token_ids.push(best_idx as i32);
            }
        } else if dim2 == n_vocab {
            // [B, T, V] - iterate over T (dim 1)
            for t in 0..dim1 {
                let row = output_array.slice(s![0, t, ..]);
                let (best_idx, _) = row.iter().enumerate().fold(
                    (0, f32::NEG_INFINITY),
                    |(acc_idx, acc_val), (i, &val)| {
                        if val > acc_val {
                            (i, val)
                        } else {
                            (acc_idx, acc_val)
                        }
                    },
                );
                token_ids.push(best_idx as i32);
            }
        } else {
            return Err(format!(
                "Unexpected output shape: {:?}, expected one dimension to be vocab size {}",
                shape, n_vocab
            )
            .into());
        }

        self.ids_to_text(token_ids)
    }

    /// Destroys the `SenseVoiceSmall` instance, releasing associated resources.
    ///
    /// This method ensures that the RKNN model resources are properly cleaned up.
    ///
    /// # Errors
    ///
    /// Returns an error if the RKNN model destruction fails.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sensevoice_rs::{silero_vad::VadConfig, SenseVoiceSmall};
    ///
    /// let svs = SenseVoiceSmall::init(VadConfig::default()).expect("Failed to initialize");
    /// svs.destroy().expect("Failed to destroy SenseVoiceSmall");
    /// ```
    pub fn destroy(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    /// Prepares input data for RKNN inference with advanced configuration.
    ///
    /// This method constructs the input tensor by combining language embeddings, event/emotion embeddings,
    /// text normalization embeddings, and scaled audio features, then pads or truncates it to match the expected shape.
    /// It returns the flattened `[1, n_seq, 560]` tensor, ready for `Rknn::input_set_slice`.
    ///
    /// # Arguments
    ///
    /// * `feats` - A 2D array of audio features.
    /// * `language` - Index of the language embedding to use (0 for auto).
    /// * `use_itn` - Whether to use inverse text normalization (true) or not (false).
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding is missing or tensor concatenation or padding fails.
    #[cfg(feature = "rknpu")]
    fn prepare_rknn_input_advanced(
        &self,
        feats: &Array2<f32>,
        language: usize,
        use_itn: bool,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        // 提取嵌入向量
        let embedding = self.embedding.as_ref().ok_or("Embedding not loaded")?;

        let language_query = embedding.slice(s![language, ..]).insert_axis(Axis(0));
        let text_norm_idx = if use_itn { 14 } else { 15 };
        let text_norm_query = embedding.slice(s![text_norm_idx, ..]).insert_axis(Axis(0));
        let event_emo_query = embedding.slice(s![1..=2, ..]).to_owned();

        // 縮放語音特徵
        let speech = feats.mapv(|x| x * 0.5);

        // 沿著幀軸串接
        let input_content = ndarray::concatenate(
            Axis(0),
            &[
                language_query.view(),
                event_emo_query.view(),
                text_norm_query.view(),
                speech.view(),
            ],
        )?;

        // 填充或截斷至 [n_seq , 560]
        let total_frames = input_content.shape()[0];
        let padded_input = if total_frames < self.n_seq {
            let mut padded = Array2::zeros((self.n_seq, 560));
            padded
                .slice_mut(s![..total_frames, ..])
                .assign(&input_content);
            padded
        } else {
            input_content.slice(s![..self.n_seq, ..]).to_owned()
        };
        // Add batch dimension
        let input_3d: Array3<f32> = padded_input.insert_axis(Axis(0)); // [1, n_seq , 560]

        // Ensure contiguous memory and flatten to 1D
        let contiguous_input = input_3d.as_standard_layout(); // Row-major contiguous
        let flattened_input: Vec<f32> = contiguous_input
            .into_shape_with_order(self.n_seq * 560)? // Flatten to [95760]
            .to_vec(); // Owned Vec<f32>

        Ok(flattened_input)
    }
}

#[cfg(test)]
mod tests {
    use super::SenseVoiceSmall;

    /// rknn-rs 0.3 made `Rknn` `!Sync`; the context sits behind a mutex so a
    /// `SenseVoiceSmall` can still be shared between threads (e.g. in an `Arc`).
    #[test]
    fn sensevoice_small_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SenseVoiceSmall>();
    }
}
