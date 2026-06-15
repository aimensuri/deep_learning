import torch
import torch.nn as nn
import numpy as np
import random
import pickle
import gradio as gr

from music21 import (
    note,
    chord,
    stream,
    instrument
)

# =========================
# DEVICE
# =========================

device = torch.device("cpu")

# =========================
# LOAD MAPPINGS
# =========================

with open("note_mappings.pkl", "rb") as f:
    mappings = pickle.load(f)

note_to_int = mappings["note_to_int"]
int_to_note = mappings["int_to_note"]
vocab_size = mappings["vocab_size"]

sequence_length = 30

# =========================
# MODEL
# =========================

class MusicLSTM(nn.Module):

    def __init__(self, vocab_size):

        super(MusicLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(
            128,
            vocab_size
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out


# =========================
# LOAD MODEL
# =========================

model = MusicLSTM(vocab_size)

model.load_state_dict(
    torch.load(
        "music_model.pth",
        map_location=device
    )
)

model.eval()

# =========================
# GENERATE MUSIC
# =========================

def generate_music(num_notes):

    pattern = np.random.randint(
        0,
        vocab_size,
        sequence_length
    ).astype(np.float32)

    prediction_output = []

    for _ in range(num_notes):

        prediction_input = torch.tensor(
            pattern,
            dtype=torch.float32
        ).reshape(
            1,
            sequence_length,
            1
        )

        with torch.no_grad():

            prediction = model(
                prediction_input
            )

        prediction = torch.softmax(
            prediction[0],
            dim=0
        ).numpy()

        index = np.random.choice(
            range(len(prediction)),
            p=prediction
        )

        result = int_to_note[index]

        prediction_output.append(result)

        pattern = np.append(
            pattern[1:],
            index / float(vocab_size)
        )

    # =========================
    # CREATE MIDI
    # =========================

    offset = 0

    output_notes = []

    for pattern in prediction_output:

        try:

            # Chord or MIDI number
            if (
                "." in str(pattern)
                or str(pattern).isdigit()
            ):

                notes_in_chord = (
                    str(pattern).split(".")
                )

                notes_list = []

                for current_note in notes_in_chord:

                    try:

                        new_note = note.Note(
                            int(current_note)
                        )

                    except:

                        new_note = note.Note("C4")

                    new_note.storedInstrument = (
                        instrument.Piano()
                    )

                    notes_list.append(
                        new_note
                    )

                new_chord = chord.Chord(
                    notes_list
                )

                new_chord.offset = offset

                output_notes.append(
                    new_chord
                )

            else:

                new_note = note.Note(
                    str(pattern)
                )

                new_note.offset = offset

                new_note.storedInstrument = (
                    instrument.Piano()
                )

                output_notes.append(
                    new_note
                )

        except Exception:

            fallback = note.Note("C4")

            fallback.offset = offset

            output_notes.append(
                fallback
            )

        offset += 0.5

    midi_stream = stream.Stream(
        output_notes
    )

    output_file = "generated_music.mid"

    midi_stream.write(
        "midi",
        fp=output_file
    )

    return output_file


# =========================
# GRADIO UI
# =========================

interface = gr.Interface(
    fn=generate_music,
    inputs=gr.Slider(
        minimum=50,
        maximum=500,
        value=200,
        step=10,
        label="Number of Notes"
    ),
    outputs=gr.File(
        label="Generated MIDI File"
    ),
    title="AI Music Generator",
    description="""
    Generate MIDI music using a trained LSTM model.
    """
)

if __name__ == "__main__":
    interface.launch()