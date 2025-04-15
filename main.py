#!/usr/bin/env python3
import argparse
import os
import subprocess
import requests
#from transcribe import transcribe

def download_from_gdrive(file_id, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    subprocess.run(["curl", "-L", "-o", destination, url], check=True) 


def main():
    parser = argparse.ArgumentParser(description="Parse input/output files.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input .mp3 file")
    parser.add_argument("-o", "--output", required=True, help="Path to the output .midi file")
    args = parser.parse_args()

    mp3_path = args.input
    midi_path = args.output

    pretrained_path = "model/musicfm/data/pretrained_msd.pt"
    fine_tuned_path = "logs/Multi_longer_seq_length_frozen_enc_silu/le2bzt53/checkpoints/last.ckpt"

    pretrained_id = "1FqqMfcdqeiRr1v7sdrfkqPpr0Vs7e9nZ"
    fine_tuned_id = "1hp-6D1yYvPxXCXDQyXRQRJArle8R-VfB"

    # Download fine-tuned model if missing
    if not os.path.isfile(fine_tuned_path):
        print(f"Checkpoint not found at {fine_tuned_path}. Downloading...")
        download_from_gdrive(fine_tuned_id, fine_tuned_path)
    else:
        print(f"Found fine-tuned checkpoint at {fine_tuned_path}.")

    # Download pretrained model if missing
    if not os.path.isfile(pretrained_path):
        print(f"Pretrained model not found at {pretrained_path}. Downloading...")
        download_from_gdrive(pretrained_id, pretrained_path)
    else:
        print(f"Found pretrained weights at {pretrained_path}.")

    # Call the transcription process
    print(f"Transcribing {mp3_path} -> {midi_path}")
    #transcribe(mp3_path, midi_path)

if __name__ == "__main__":
    main()
