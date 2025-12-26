# Computer Vision Demos

These are some simple computer vision demos I put together at one point. Do they do anything impressive? Not really. Are they good starter templates for doing more interesting things? Yeah, probably. I originally made these for students to reference and then touched them up further into their current state.

## Setup

These demos were tested with python 3.12.9 and OpenCV 4.11.0. If you use other versions, your mileage may vary, but forward/backward compatibility should be fairly good with how basic these examples are. To install OpenCV for python run `pip install opencv-contrib-python`. Oh, and you'll also need numpy if you don't already have it. You should also probably be using some kind of virtual environment or package manager. But you probably already knew that.

You'll also need to grab copies of `haarcascade_frontalface_default.xml` and `lbfmodel.yaml` for face localization and face landmark detection, respectively. They exist online. I believe in your ability to find them. Put them in the same directory as the demo scripts once you get them.

These demos were set up for my PC and have some relevant camera property code. You might need to fix the camera codec and play around with the exposure to make the demos work well for you.

## Motion Detection

Behold, `motion_detection.py`! This demo shows off how simple adaptive background subtraction works and there are some changeable parameters to play with in real time. Currently it's using grayscale images for doing background subtraction, but you could use any channel or combination of channels, really. Feel free to tinker. That's what these are here for.

## Face Detection

Now we have `face_detection_single.py` which does basic face localization using a Haar cascade classifier on a single thread. Run the script and there will be a box around your face! Invite a friend and you'll have multiple boxes (oh how fancy)! Are there more accurate ways of doing face localization? Absolutely. Is this a fast approach that can be run in real time on very limited hardware? Yes. That's one of the core advantages of this approach is that it's very fast. Previously I've used this to do visual servoing on a robot. Long story short, the robot would move its head to make sure you were always in or close to the center of the frame. Nobody ever told it that staring was rude.

## Face Detection (Multithreaded)

`face_detection_multi.py` is very similar to `face_detection_single.py` except it runs the classifier on a separate thread. This allows for a fluid video stream on the main thread with the classification and some other expensive operation happening on a separate thread. If everything was on the main thread, the video feed would appear choppy, which isn't ideal in a lot of cases. Currently the expensive operation is just having the thread sleep, but it gets the point across. Put whatever processing you want where the sleep is and you'll be fine.

## Face Landmark Detection

`face_landmarks_single.py` is an extension of `face_detection_single.py`. This demo adds face landmark detection onto detected faces. This version runs on a single thread. There is no multi-threaded version of this yet. That's an exercise left to the reader.
