package model

import (
	"context"

	"github.com/ollama/ollama/llm"
)

// SpeechModel batches generation over independently owned speech requests.
// All methods run on the MLX worker. DecodeSpeech shares model computation
// across the supplied states; output rows correspond to input rows.
type SpeechModel interface {
	NewSpeech(context.Context, llm.SpeechRequest) (SpeechState, error)
	DecodeSpeech([]SpeechState) ([]SpeechOutput, error)
}

// SerialSpeechModel generates one request on the MLX worker and emits 24 kHz
// mono audio as it becomes available.
type SerialSpeechModel interface {
	Speak(context.Context, llm.SpeechRequest, func([]float32) error) error
}

// SpeechState owns one request's caches, sampling history and codec stream.
// Close runs on the MLX worker after completion, cancellation or failure.
type SpeechState interface {
	Close()
}

type SpeechOutput struct {
	Samples []float32 // CPU-owned 24 kHz mono audio.
	Done    bool
	Err     error // A request-local failure; peers may continue.
}

// SpeechRequestValidator checks model-specific options before streaming begins.
type SpeechRequestValidator interface {
	ValidateSpeechRequest(llm.SpeechRequest) error
}
