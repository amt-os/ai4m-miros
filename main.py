#!/usr/bin/env python3
import argparse
import os
import glob
#from transcribe import transcribe

def main():
    parser = argparse.ArgumentParser(description="Parse input/output files.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input .mp3 file")
    parser.add_argument("-o", "--output", required=True, help="Path to the output .midi file")
    args = parser.parse_args()
    
    
    mp3_path = args.input
    midi_path = args.output
    
    fine_tuned_path = "logs/Multi_longer_seq_length_frozen_enc_silu/le2bzt53/checkpoints/last.ckpt"
        
        # Check if the model weights exist
    if not os.path.isfile(fine_tuned_path):
        print(f"Checkpoint file not found at {fine_tuned_path}. Trying to reconstruct from parts...")

        part_pattern = fine_tuned_path + "_part_*"
        part_files = sorted(glob.glob(part_pattern))
        
        if part_files:
            with open(fine_tuned_path, "wb") as outfile:
                for part in part_files:
                    with open(part, "rb") as infile:
                        outfile.write(infile.read())
            print(f"Successfully reconstructed checkpoint at {fine_tuned_path}")
        else:
            print("No checkpoint parts found. Exiting.")
            return
    else:
        print(f"Found Finetuned weights checkpoint at {fine_tuned_path}")

    print("Initiating Transcription")    
    transcribe(mp3_path, midi_path)

if __name__ == "__main__":
    main()
