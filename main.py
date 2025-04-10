#!/usr/bin/env python3
import argparse
from transcribe import transcribe
def main():
    parser = argparse.ArgumentParser(description="Parse input/output files.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input .mp3 file")
    parser.add_argument("-o", "--output", required=True, help="Path to the output .midi file")
    args = parser.parse_args()
    
    
    mp3_path = args.input
    
    midi_path = args.output
    
    transcribe(mp3_path, midi_path)

if __name__ == "__main__":
    main()
