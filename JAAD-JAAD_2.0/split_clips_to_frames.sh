#!/bin/bash
# This script creates sequences of frames from only the videos listed in split_ids/test.txt
# extracting frames (default fps)

CLIPS_DIR=JAAD_clips           # path to the directory with mp4 videos
FRAMES_DIR=images              # path to the directory for frames
SPLIT_FILE=split_ids/all_videos/test.txt  # path to the test split file

################################################################

# Create the output directory if it doesn’t exist
mkdir -p "${FRAMES_DIR}"

# Loop over each video ID in the test split file
while read -r vid; do
    # Remove any stray carriage return characters
    vid=$(echo "$vid" | tr -d '\r')

    file="${CLIPS_DIR}/${vid}.mp4"

    # Skip if file does not exist
    if [ ! -f "$file" ]; then
        echo "Skipping: $file not found"
        continue
    fi

    # Make a directory for each frame sequence
    mkdir -p "${FRAMES_DIR}/${vid}"

    echo "Processing $vid"

    # Extract frames at default fps
    ffmpeg -i "$file" "${FRAMES_DIR}/${vid}/%05d.jpeg"

done < "$SPLIT_FILE"

# Original code for extracting 2 FPS frames (commented out)
: '
while read -r vid; do
    vid=$(echo "$vid" | tr -d '\r')
    file="${CLIPS_DIR}/${vid}.mp4"
    if [ ! -f "$file" ]; then
        echo "Skipping: $file not found"
        continue
    fi
    mkdir -p "${FRAMES_DIR}/${vid}"
    ffmpeg -i "$file" -vf fps=2 "${FRAMES_DIR}/${vid}/%05d.png"
done < "$SPLIT_FILE"
'
