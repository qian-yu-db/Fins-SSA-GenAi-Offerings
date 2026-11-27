#!/bin/bash

# Convert all .wav files in a directory to .mp3 format using ffmpeg

DIR="${1:-.}"

if [ ! -d "$DIR" ]; then
    echo "Error: Directory '$DIR' does not exist"
    exit 1
fi

shopt -s nullglob
wav_files=("$DIR"/*.wav)

if [ ${#wav_files[@]} -eq 0 ]; then
    echo "No .wav files found in '$DIR'"
    exit 0
fi

echo "Converting ${#wav_files[@]} .wav file(s) to .mp3..."

for f in "${wav_files[@]}"; do
    output="${f%.wav}.mp3"
    echo "Converting: $(basename "$f")"
    ffmpeg -i "$f" -codec:a libmp3lame -qscale:a 2 "$output" -y -loglevel error
done

echo "Done."
