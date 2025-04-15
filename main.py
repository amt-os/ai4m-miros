#!/usr/bin/env python3
import argparse
import os
import subprocess
import requests
#from transcribe import transcribe

def download_file_from_google_drive(id, destination):
    def get_confirm_token(response):
        for key, value in response.cookies.items():
            if key.startswith('download_warning'):
                return value

        return None

    def save_response_content(response, destination):
        CHUNK_SIZE = 32768
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        with open(destination, "wb") as f:
            for chunk in response.iter_content(CHUNK_SIZE):
                if chunk: # filter out keep-alive new chunks
                    f.write(chunk)

    URL = "https://docs.google.com/uc?export=download"

    session = requests.Session()

    response = session.get(URL, params = { 'id' : id }, stream = True)
    token = get_confirm_token(response)

    if token:
        params = { 'id' : id, 'confirm' : token }
        response = session.get(URL, params = params, stream = True)

    save_response_content(response, destination)    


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
        download_file_from_google_drive(fine_tuned_id, fine_tuned_path)
    else:
        print(f"Found fine-tuned checkpoint at {fine_tuned_path}.")

    # Download pretrained model if missing
    if not os.path.isfile(pretrained_path):
        print(f"Pretrained model not found at {pretrained_path}. Downloading...")
        download_file_from_google_drive(pretrained_id, pretrained_path)
    else:
        print(f"Found pretrained weights at {pretrained_path}.")

    # Call the transcription process
    print(f"Transcribing {mp3_path} -> {midi_path}")
    #transcribe(mp3_path, midi_path)

if __name__ == "__main__":
    main()
