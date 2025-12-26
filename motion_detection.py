import os
import time

import cv2
import numpy as np

# Set some display options
WIDTH = 640
HEIGHT = 480
SCALE = 1
WIN_TEXT = "Motion Detection"

S_WIDTH = WIDTH * SCALE
S_HEIGHT = HEIGHT * SCALE

# Rendering colors
COLOR_ADAPT = (1.0, 0.5, 0.8)
COLOR_BG = (0.5, 0.8, 1.0)
COLOR_PREV = (0.8, 1.0, 0.5)

# Set some control keys
KEY_ESC = 27
KEY_SPACE = 32
KEY_W = 119
KEY_S = 115
KEY_D = 100
KEY_A = 97
KEY_T = 116

# Font Parameters
TEXT_FONT = cv2.FONT_HERSHEY_DUPLEX
TEXT_X = 4
TEXT_Y = 16
TEXT_SCALE = 0.5
TEXT_COLOR_IN = (63, 63, 255)
TEXT_COLOR_OUT = (0, 0, 0)
TEXT_THICK_IN = 1
TEXT_THICK_OUT = 3

TEXT_POS_UL = (TEXT_X, TEXT_Y)
TEXT_POS_UR = (TEXT_X + S_WIDTH, TEXT_Y)
TEXT_POS_BL = (TEXT_X, TEXT_Y + S_HEIGHT)
TEXT_POS_BR = (TEXT_X + S_WIDTH, TEXT_Y + S_HEIGHT)

# Adaptive background subtraction parameters
threshold = 0.2
alpha = 0.3
use_threshold = False
do_reset = False

if __name__ == "__main__":
    # Display controls
    print("Press ESC to quit")
    print("Press Space to reset background image")
    print("Press W to increase alpha by 0.1 (0.0 to 1.0)")
    print("Press S to decrease alpha by 0.1 (0.0 to 1.0)")
    print("Press D to increase threshold by 0.05 (0.05 to 0.50)")
    print("Press A to decrease threshold by 0.05 (0.05 to 0.50)")
    print("Press T to toggle threshold usage")
    # Set up live webcam input
    if os.name == "nt":  # Windows
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:  # Not Windows
        camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    # Set camera exposure (control brightness)
    # My camera is a bit too bright and defaults to -4, decrease slightly
    camera.set(cv2.CAP_PROP_EXPOSURE, -5)

    # Set camera codec, only adjust if you want a headache or it doesn't work OOTB
    camera.set(
        cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG")
    )  # For me, uncompressed YUY2, compressed MJPG

    # Turn off autofocus if it's on by default
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    # Create a window
    cv2.namedWindow(WIN_TEXT)

    # Variables for handling frames
    run_loop = True
    framerate = 0.0
    framerate_res = 10
    current_frame = 0
    start = time.time()  # First frame time

    # Get initial images before entering loop
    status, adapt_img = camera.read()
    if status is False:
        print("Error getting image from camera")
        run_loop = False
    adapt_img = cv2.cvtColor(adapt_img, cv2.COLOR_RGB2GRAY)
    adapt_img = adapt_img.astype("float32") / 255.0
    bg_img = adapt_img.copy()
    prev_img = adapt_img.copy()

    # Main loop for execution
    while run_loop:
        # Get a new image
        status, img = camera.read()
        if status is False:
            print("Error getting image from camera")
            break

        # Preprocess the input image
        g_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        g_img = g_img.astype("float32") / 255.0

        # Reset if needed
        if do_reset:
            adapt_img = g_img.copy()
            bg_img = g_img.copy()
            prev_img = g_img.copy()
            do_reset = False

        # Compute absolute value of differences between current and background images
        adapt_result = abs(g_img - adapt_img)
        bg_result = abs(g_img - bg_img)
        prev_result = abs(g_img - prev_img)
        if use_threshold:
            adapt_result = adapt_result > threshold
            bg_result = bg_result > threshold
            prev_result = prev_result > threshold

        # Alpha blend current and background images to become new background image
        adapt_img = alpha * g_img + (1.0 - alpha) * adapt_img
        # Set previous image to current image
        prev_img = g_img.copy()

        # Format output images
        adapt_result = (
            np.dstack(
                (
                    adapt_result * COLOR_ADAPT[0],
                    adapt_result * COLOR_ADAPT[1],
                    adapt_result * COLOR_ADAPT[2],
                )
            )
            * 255.0
        ).astype("uint8")
        bg_result = (
            np.dstack(
                (
                    bg_result * COLOR_BG[0],
                    bg_result * COLOR_BG[1],
                    bg_result * COLOR_BG[2],
                )
            )
            * 255.0
        ).astype("uint8")
        prev_result = (
            np.dstack(
                (
                    prev_result * COLOR_PREV[0],
                    prev_result * COLOR_PREV[1],
                    prev_result * COLOR_PREV[2],
                )
            )
            * 255.0
        ).astype("uint8")

        # Resize final output
        img = cv2.resize(img, (int(S_WIDTH), int(S_HEIGHT)))
        adapt_result = cv2.resize(adapt_result, (int(S_WIDTH), int(S_HEIGHT)))

        # Combine two images for visualizing output
        upper_out = np.hstack((img, adapt_result))
        lower_out = np.hstack((bg_result, prev_result))
        final_out = np.vstack((upper_out, lower_out))

        # Add text to output image
        cv2.putText(
            final_out,
            "Camera - {:.2f} FPS".format(framerate),
            TEXT_POS_UL,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_OUT,
            TEXT_THICK_OUT,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Camera - {:.2f} FPS".format(framerate),
            TEXT_POS_UL,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_IN,
            TEXT_THICK_IN,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Adaptive (alpha={})".format(alpha),
            TEXT_POS_UR,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_OUT,
            TEXT_THICK_OUT,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Adaptive (alpha={})".format(alpha),
            TEXT_POS_UR,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_IN,
            TEXT_THICK_IN,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Static Background (alpha=0.0)",
            TEXT_POS_BL,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_OUT,
            TEXT_THICK_OUT,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Static Background (alpha=0.0)",
            TEXT_POS_BL,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_IN,
            TEXT_THICK_IN,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Previous Frame (alpha=1.0)",
            TEXT_POS_BR,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_OUT,
            TEXT_THICK_OUT,
            cv2.LINE_AA,
        )
        cv2.putText(
            final_out,
            "Previous Frame (alpha=1.0)",
            TEXT_POS_BR,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR_IN,
            TEXT_THICK_IN,
            cv2.LINE_AA,
        )

        # Show your final output in the window
        cv2.imshow(WIN_TEXT, final_out)

        # Compute FPS every so often
        current_frame += 1
        if current_frame >= framerate_res:
            end = time.time()
            framerate = framerate_res / (end - start)
            current_frame = 0
            start = end

        # Check to see if a key was pressed this frame
        k = cv2.waitKey(1)
        # ESC pressed, exit loop
        if k % 256 == KEY_ESC:
            print("ESC pressed, closing...")
            break
        if k % 256 == KEY_SPACE:
            do_reset = True
            print("Space pressed, resetting base image")
        if k % 256 == KEY_W:
            alpha = round(alpha + 0.1, 1)
            if alpha > 1.0:
                alpha = 1.0
            print("W pressed, alpha increased to {}".format(alpha))
        if k % 256 == KEY_S:
            alpha = round(alpha - 0.1, 1)
            if alpha < 0.0:
                alpha = 0.0
            print("S pressed, alpha decreased to {}".format(alpha))
        if k % 256 == KEY_D:
            threshold = round(threshold + 0.05, 2)
            if threshold > 0.5:
                threshold = 0.5
            print("D pressed, threshold increased to {}".format(threshold))
        if k % 256 == KEY_A:
            threshold = round(threshold - 0.05, 2)
            if threshold < 0.0:
                threshold = 0.0
            print("A pressed, threshold decreased to {}".format(threshold))
        if k % 256 == KEY_T:
            use_threshold = not use_threshold
            print("T pressed, threshold toggled to {}".format(use_threshold))

    # Close window of program
    cv2.destroyAllWindows()
