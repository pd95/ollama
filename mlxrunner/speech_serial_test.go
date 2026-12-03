package mlxrunner

import (
	"bytes"
	"context"
	"errors"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlxrunner/model"
)

type serialSpeechTestModel struct {
	model.Model
	speak func(context.Context, llm.SpeechRequest, func([]float32) error) error
}

func (m serialSpeechTestModel) Speak(ctx context.Context, req llm.SpeechRequest, emit func([]float32) error) error {
	return m.speak(ctx, req, emit)
}

func TestSerialSpeechStreamsAndReleasesSlot(t *testing.T) {
	s := &batchScheduler{r: &Runner{}, slots: make([]*batchSlot, 1)}
	for _, disconnect := range []bool{true, false} {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		audio := []float32{0.25, -0.25}
		req := &speechRequest{
			ctx: ctx, input: llm.SpeechRequest{Input: "Hello"},
			queue: &audioQueue{ready: make(chan struct{}, 1)}, done: make(chan error, 1),
		}
		s.r.Model = serialSpeechTestModel{speak: func(_ context.Context, input llm.SpeechRequest, emit func([]float32) error) error {
			if input.Input != req.input.Input {
				t.Fatalf("input = %q, want %q", input.Input, req.input.Input)
			}
			if err := emit(audio); err != nil {
				t.Fatal(err)
			}
			if len(req.queue.pending) != 1 || !bytes.Equal(req.queue.pending[0], pcm16(audio)) {
				t.Fatal("PCM did not reach the writer queue during generation")
			}
			if disconnect {
				cancel()
			}
			return emit(audio)
		}}
		s.admitSpeech(req)
		if !s.decodeSpeech() || s.slots[0].busy() {
			t.Fatal("serial speech must release its slot after the call")
		}
		wantChunks := 2
		var wantErr error
		if disconnect {
			wantChunks, wantErr = 1, context.Canceled
		}
		select {
		case err := <-req.done:
			if !errors.Is(err, wantErr) || len(req.queue.pending) != wantChunks {
				t.Fatalf("completion = %v with %d chunks, want %v with %d", err, len(req.queue.pending), wantErr, wantChunks)
			}
		default:
			t.Fatal("serial speech did not release its waiting handler")
		}
	}
}
