#!/usr/bin/env python3
import argparse
import os
import subprocess
# Uncomment this once you have the transcribe function defined
#from transcribe import transcribe

def download_from_gdrive(file_id, dest_path):
    # Create the destination directory if it doesn't exist
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    print(f"Downloading from Google Drive to {dest_path}...")
    cookie_path = "/tmp/gdrive_cookie.txt"

    # Step 1: Get the confirmation token
    confirm_cmd = [
        "curl", "-sc", cookie_path,
        f"https://drive.google.com/uc?export=download&id={file_id}"
    ]
    confirm_result = subprocess.run(confirm_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    confirm_token = ""
    for line in confirm_result.stdout.decode().splitlines():
        if "confirm=" in line:
            confirm_token = line.split("confirm=")[-1].split("&")[0]
            break

    # Step 2: Download the file using the confirmation token
    download_cmd = [
        "curl", "-Lb", cookie_path,
        f"https://drive.google.com/uc?export=download&confirm={confirm_token}&id={file_id}",
        "-o", dest_path
    ]
    subprocess.run(download_cmd, check=True)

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
