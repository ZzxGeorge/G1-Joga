import csv
import ast
import re
import os
from glob import glob

INPUT_DIR = 'legged_lab/envs/booster/datasets/txt_828select_clip'
TXT_FILES = glob(os.path.join(INPUT_DIR, '*.txt'))


if __name__ == '__main__':
    for input_path in TXT_FILES:
        output_path = input_path.replace('.txt', '.csv')

        with open(input_path, 'r') as f:
            text = f.read()

        frames_match = re.search(r'"Frames"\s*:\s*\[(.*?)]\s*\]', text, re.DOTALL)
        if not frames_match:
            print(f'failed to find Frames data: {input_path}')
            continue
        frames_str = frames_match.group(1)

        lines = frames_str.split('\n')
        rows = []
        for line in lines:
            line = line.strip()
            if line.startswith('[') and line.endswith('],'):
                line = line[:-1]
            if line.startswith('[') and line.endswith(']'):
                try:
                    row = ast.literal_eval(line)
                    rows.append(row)
                except Exception:
                    pass

        if not rows:
            print(f'failed to parse Frames data: {input_path}')
            continue

        with open(output_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            for row in rows:
                writer.writerow(row[:30])

        print(f'Extracted first 30 columns and saved to: {output_path}')
