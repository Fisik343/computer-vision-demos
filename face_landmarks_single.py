import os
import time

import cv2

esc_key = 27
window_name = "Face detection w/ landmarks"

text_font = cv2.FONT_HERSHEY_DUPLEX
text_pos_line1 = (4, 16)
text_pos_line2 = (4, 36)
text_scale = 0.6
line_color_in = (63, 63, 255)
line_color_out = (0, 0, 0)
line_thick_in = 1
line_thick_out = 3

framerate_res = 10

# Set up the classifier
classifier = cv2.CascadeClassifier("./haarcascade_frontalface_default.xml")
landmark_model = cv2.face.createFacemarkLBF()
landmark_model.loadModel("./lbfmodel.yaml")

if __name__ == "__main__":
    # Set up camera
    if os.name == "nt":  # Windows
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:  # Not Windows
        camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Set width
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # Set height

    # Set camera codec, only adjust if you want a headache or it doesn't work OOTB
    camera.set(
        cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG")
    )  # For me, uncompressed YUY2, compressed MJPG

    # Set camera exposure (control brightness)
    # My camera is a bit too bright and defaults to -4, decrease slightly
    camera.set(cv2.CAP_PROP_EXPOSURE, -5)

    # Turn off autofocus if it's on by default
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    # Create the window
    cv2.namedWindow(window_name)

    # Variables for handling frames
    framerate = 0.0
    fps_counter = 0
    start = time.time()  # First frame time

    # The main loop
    while True:
        read_success, img = camera.read()

        # Frame is good
        if read_success and img is not None:
            # Do the detection
            g_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            faces = classifier.detectMultiScale(
                g_img, scaleFactor=1.2, minNeighbors=10, minSize=(16, 16)
            )

            # Render boxes around most recent set of faces
            for face in faces:
                cv2.rectangle(
                    img,
                    (face[0], face[1]),
                    (face[0] + face[2], face[1] + face[3]),
                    line_color_out,
                    line_thick_out,
                )
                cv2.rectangle(
                    img,
                    (face[0], face[1]),
                    (face[0] + face[2], face[1] + face[3]),
                    line_color_in,
                    line_thick_in,
                )

            if len(faces):
                # Get landmarks
                _, landmarks = landmark_model.fit(g_img, faces)

                # Render landmarks
                for landmark in landmarks:
                    for x, y in landmark[0]:
                        cv2.circle(img, (int(x), int(y)), 2, (255, 255, 0), -1)

            # Add framerate to output image
            cv2.putText(
                img,
                "{:.2f} FPS - Press ESC to quit".format(framerate),
                text_pos_line1,
                text_font,
                text_scale,
                line_color_out,
                line_thick_out,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                "{:.2f} FPS - Press ESC to quit".format(framerate),
                text_pos_line1,
                text_font,
                text_scale,
                line_color_in,
                line_thick_in,
                cv2.LINE_AA,
            )

            # Add number of faces detected to image
            cv2.putText(
                img,
                "Number of faces detected: {}".format(len(faces)),
                text_pos_line2,
                text_font,
                text_scale,
                line_color_out,
                line_thick_out,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                "Number of faces detected: {}".format(len(faces)),
                text_pos_line2,
                text_font,
                text_scale,
                line_color_in,
                line_thick_in,
                cv2.LINE_AA,
            )

            # Render image to screen
            cv2.imshow(window_name, img)

            # Compute FPS every so often
            fps_counter += 1
            if fps_counter >= framerate_res:
                end = time.time()
                framerate = framerate_res / (end - start)
                fps_counter = 0
                start = end

        # Error: getting frame failed, skip frame
        else:
            pass

        # Check to see if a key was pressed this frame
        k = cv2.waitKey(1)
        # ESC pressed, exit loop
        if k % 256 == esc_key:
            print("ESC pressed, closing...")
            break

    # Cleanup
    camera.release()
    cv2.destroyAllWindows()
