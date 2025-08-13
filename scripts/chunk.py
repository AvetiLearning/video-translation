# MIT License
#
# Copyright (c) 2025 Aveti Learning Pvt Ltd
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import argparse
import tempfile
import logging
import concurrent.futures

import tqdm
import os
import json
import sys

import numpy as np
import moviepy.editor as mp

VIDEO_CODEC = "libx264"
THREADS = os.cpu_count()
PROCESS_COUNT = os.cpu_count()
DEBUG = bool(os.environ.get("DEBUG", False))

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if DEBUG else logging.INFO)

handler = logging.StreamHandler(stream=sys.stdout)  # Explicitly set to stdout
handler.setLevel(logging.DEBUG if DEBUG else logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)


def structured_log(message, **kwargs):
    """Logs structured data for CloudWatch."""
    log_data = {"message": message, **kwargs}
    logger.info(json.dumps(log_data))


def calculate_histogram_entropy(image):
    hist, _ = np.histogram(image.ravel(), bins=256, range=[0, 256])
    probabilities = hist / np.sum(hist)
    entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
    return entropy


def calculate_shannon_entropy(image):
    hist, _ = np.histogram(image.ravel(), bins=256, range=[0, 256])
    probabilities = hist / np.sum(hist)
    non_zero_probabilities = probabilities[probabilities != 0]
    entropy = -np.sum(non_zero_probabilities * np.log2(non_zero_probabilities))
    return entropy


def process_frame(frame_data, entropy_function):
    frame_index, frame = frame_data
    entropy = entropy_function(frame)
    return frame_index, entropy


def chunk_video_multiprocess(input_file, output_folder, threshold, entropy_function):
    structured_log(
        "chunk_video_multiprocess",
        input_file=input_file,
        output_folder=output_folder,
        threshold=threshold,
    )

    def save_video_chunk(start, end, index):
        chunk_filename = f"{output_folder}/chunk_{str(index).zfill(3)}.mp4"
        structured_log(
            "save_video_chunk",
            start=start,
            end=end,
            index=index,
            chunk_filename=chunk_filename,
        )
        subclip = video.subclip(start / video.fps, end / video.fps)
        subclip.write_videofile(
            chunk_filename,
            codec=VIDEO_CODEC,
            fps=video.fps,
            logger=None,
            write_logfile=False,
            threads=THREADS,
        )
        frame_timestamp = int((start + end) / (2 * video.fps))
        video.save_frame(chunk_filename.replace(".mp4", ".jpg"), t=frame_timestamp)

    video = mp.VideoFileClip(input_file)
    fps = video.fps
    frame_count = int(video.reader.nframes) - 1

    print(f"{frame_count=}")
    print(f"{fps=}")
    prev_entropy = None
    chunk_start = 1
    data = {"frame_count": frame_count, "fps": fps, "chunks": []}
    completed = 0
    frames = [
        (frame_index, video.get_frame(frame_index / fps))
        for frame_index in range(1, int(frame_count) + 1)
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=PROCESS_COUNT) as executor:
        futures = {
            executor.submit(process_frame, frame_data, entropy_function): frame_data[0]
            for frame_data in frames
        }

        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures), total=frame_count
        ):
            frame_index, entropy = future.result()
            if (
                prev_entropy is not None
                and abs(entropy - prev_entropy) >= threshold
                and int((frame_index - chunk_start + 1) / fps) >= 2
            ) or frame_index == frame_count:
                completed += 1
                chunk_end = frame_index
                data["chunks"].append(
                    {
                        "index": completed,
                        "start_frame": chunk_start,
                        "end_frame": frame_index,
                        "duration": int((frame_index - chunk_start + 1) / fps),
                        "entropy_change": abs(entropy - prev_entropy)
                        if prev_entropy is not None
                        else None,
                    }
                )
                structured_log(
                    "chunk",
                    index=completed,
                    start_frame=chunk_start,
                    end_frame=frame_index,
                )
                save_video_chunk(chunk_start, chunk_end, completed)
                chunk_start = frame_index + 1
            prev_entropy = entropy

    return data


def chunk_video(
    input_file, output_folder, threshold, entropy_function
) -> dict[str, any]:
    tmp_dir = tempfile.TemporaryDirectory()
    video = mp.VideoFileClip(input_file)
    fps = video.fps
    frame_count = int(video.reader.nframes) - 1
    structured_log("chunk_video", frame_count=frame_count, fps=fps, threshold=threshold)
    prev_entropy = None
    chunk_start = 1
    data = {
        "frame_count": frame_count,
        "fps": fps,
        "threshold": threshold,
        "chunks": [],
    }
    completed: int = 0
    for frame_index in tqdm.tqdm(range(1, int(frame_count) + 1)):
        frame = video.get_frame(frame_index / fps)
        entropy = entropy_function(frame)
        # print(f"{frame_index=}, {entropy=}, {prev_entropy=}, {chunk_start=}")
        # print(prev_entropy is not None and abs(entropy - prev_entropy) >= threshold and int(
        #         (frame_index - chunk_start + 1) / fps) >= 2)
        if (
            prev_entropy is not None
            and abs(entropy - prev_entropy) >= threshold
            and int((frame_index - chunk_start + 1) / fps) >= 2
        ) or frame_index == frame_count:
            completed += 1
            chunk_end = frame_index
            data["chunks"].append(
                {
                    "index": completed,
                    "start_frame": chunk_start,
                    "end_frame": frame_index,
                    "duration": int((frame_index - chunk_start + 1) / fps),
                    "entropy_change": abs(entropy - prev_entropy)
                    if prev_entropy is not None
                    else None,
                }
            )
            chunk_filename = f"{output_folder}/chunk_{str(completed).zfill(3)}.mp4"
            structured_log(
                "chunk",
                index=completed,
                start_frame=chunk_start,
                end_frame=frame_index,
                entropy=entropy,
            )
            subclip = video.subclip(chunk_start / fps, chunk_end / fps)

            # Save the video chunk with audio
            structured_log(
                "save_video_chunk",
                chunk_filename=chunk_filename,
            )
            subclip.write_videofile(
                chunk_filename,
                codec=VIDEO_CODEC,
                fps=fps,
                logger=None,
                write_logfile=False,
                threads=THREADS,
                temp_audiofile=f"{tmp_dir.name}/temp-audio-{completed}.mp3",
                audio=False,
            )
            frame_timestamp = int((chunk_start + frame_index) / (2 * fps))
            video.save_frame(chunk_filename.replace(".mp4", ".jpg"), t=frame_timestamp)
            chunk_start = frame_index + 1
        prev_entropy = entropy

    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk a video file based on entropy change.")
    parser.add_argument(
        "input_file", type=str, help="Path to the input video file."
    )
    parser.add_argument(
        "output_folder", type=str, help="Path to the output folder for video chunks."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Threshold for entropy change to create a new chunk.",
    )
    parser.add_argument(
        "--entropy_function",
        type=str,
        default="shannon",
        choices=["histogram", "shannon"],
        help="Entropy calculation method to use.",
    )

    args = parser.parse_args()
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)
    entropy_function = (
        calculate_histogram_entropy if args.entropy_function == "histogram" else calculate_shannon_entropy
    )
    structured_log(
        "main",
        input_file=args.input_file,
        output_folder=args.output_folder,
        threshold=args.threshold,
        entropy_function=args.entropy_function,
    )
    chunk_data = chunk_video(
        args.input_file, args.output_folder, args.threshold, entropy_function
    )
    structured_log("chunk_data", chunk_data=chunk_data)
