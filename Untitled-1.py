from tkinter import *
from tkinter import filedialog, messagebox
import numpy as np
import cv2 as cv
import os
from keras.models import model_from_json
from yoloDetection import detectObject, displayImage

# ✅ Point pytesseract to your Tesseract-OCR executable (adjust path if needed)
import pytesseract as tess
tess.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

main = Tk()
main.title("Number Plate Detection without Helmet")
main.geometry("900x750")
main.config(bg='LightSalmon3')

# ------------------ Global Variables ------------------ #
filename = ""
option = 0
labels_value = []
frame_count = 0
confThreshold = 0.5
nmsThreshold = 0.4
inpWidth = 416
inpHeight = 416

# ------------------ Load Labels ------------------ #
with open("Models/labels.txt", "r") as file:
    labels_value = [line.strip() for line in file]

# ------------------ Load CNN Model ------------------ #
with open('Models/model.json', "r") as json_file:
    loaded_model_json = json_file.read()
    plate_detector = model_from_json(loaded_model_json)

plate_detector.load_weights("Models/model_weights.h5")

# ------------------ Load YOLO Model ------------------ #
classesFile = "Models/obj.names"
with open(classesFile, 'r') as f:
    classes = f.read().rstrip('\n').split('\n')

modelConfiguration = "Models/yolov3-obj.cfg"
modelWeights = "Models/yolov3-obj_2400.weights"

net = cv.dnn.readNetFromDarknet(modelConfiguration, modelWeights)
net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)


# ------------------ Helper Functions ------------------ #
def getOutputsNames(net):
    layersNames = net.getLayerNames()
    return [layersNames[i - 1] for i in net.getUnconnectedOutLayers().flatten()]


def loadLibraries():
    global class_labels, cnn_model, cnn_layer_names
    with open('yolov3model/yolov3-labels') as f:
        class_labels = f.read().strip().split('\n')
    print("Loaded classes:", class_labels)

    cnn_model = cv.dnn.readNetFromDarknet('yolov3model/yolov3.cfg', 'yolov3model/yolov3.weights')
    cnn_layer_names = [cnn_model.getLayerNames()[i - 1] for i in cnn_model.getUnconnectedOutLayers().flatten()]


def upload():
    global filename
    filename = filedialog.askopenfilename(initialdir="bikes", filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if filename:
        messagebox.showinfo("File Upload", "Image uploaded successfully!")


def detectBike():
    global option
    option = 0
    if not filename:
        messagebox.showerror("Error", "Please upload an image first!")
        return

    image = cv.imread(filename)
    h, w = image.shape[:2]
    label_colors = (0, 255, 0)
    image, ops = detectObject(cnn_model, cnn_layer_names, h, w, image, label_colors, class_labels, 0)

    displayImage(image, 0)
    if ops == 1:
        option = 1


def drawPred(classId, conf, left, top, right, bottom, frame, option):
    global frame_count
    label = f"{classes[classId]}: {conf:.2f}"

    if classes[classId] == 'Helmet' and conf > 0.5:
        if option == 0 and conf < 0.9:
            cv.putText(frame, "Helmet Not Detected", (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            img = cv.imread(filename)
            img = cv.resize(img, (64, 64))
            im2arr = np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255
            preds = plate_detector.predict(im2arr)
            predict = np.argmax(preds)
            textarea.insert(END, f"\nNumber plate detected as: {labels_value[predict]}\n")
        frame_count += 1
    return frame_count


def postprocess(frame, outs, option):
    frameHeight, frameWidth = frame.shape[:2]
    classIds, confidences, boxes = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > confThreshold:
                center_x, center_y, width, height = (
                    int(detection[0] * frameWidth),
                    int(detection[1] * frameHeight),
                    int(detection[2] * frameWidth),
                    int(detection[3] * frameHeight)
                )
                left = int(center_x - width / 2)
                top = int(center_y - height / 2)
                boxes.append([left, top, width, height])
                confidences.append(float(confidence))
                classIds.append(classId)

    indices = cv.dnn.NMSBoxes(boxes, confidences, confThreshold, nmsThreshold)
    for i in indices.flatten():
        left, top, width, height = boxes[i]
        drawPred(classIds[i], confidences[i], left, top, left + width, top + height, frame, option)


def detectHelmet():
    if option == 1:
        frame = cv.imread(filename)
        blob = cv.dnn.blobFromImage(frame, 1/255, (inpWidth, inpHeight), [0, 0, 0], 1, crop=False)
        net.setInput(blob)
        outs = net.forward(getOutputsNames(net))
        postprocess(frame, outs, 0)
        cv.imshow("Helmet Detection", frame)
        cv.waitKey(0)
    else:
        messagebox.showinfo("Info", "Motorbike or person not detected first!")


def detectTripleRiding():
    global filename
    if not filename:
        messagebox.showinfo("Error", "Please upload an image first!")
        return

    image = cv.imread(filename)
    h, w = image.shape[:2]
    label_colors = (0, 255, 0)
    image, ops = detectObject(cnn_model, cnn_layer_names, h, w, image, label_colors, class_labels, 0)

    # count people (simulated logic)
    if isinstance(ops, list) and len(ops) >= 3:
        messagebox.showinfo("Triple Riding", "Triple riding detected!")
    else:
        messagebox.showinfo("Triple Riding", "No triple riding detected.")
    displayImage(image, 0)


def exitApp():
    main.destroy()


# ------------------ GUI Components ------------------ #
font_title = ('times', 18, 'bold')
title = Label(main, text="Number Plate Detection without Helmet", bg='firebrick4', fg='white', font=font_title)
title.pack(fill=X, pady=10)

font_btn = ('times', 14, 'bold')
Button(main, text="Upload Image", command=upload, font=font_btn).place(x=100, y=100)
Button(main, text="Detect Motorbike & Person", command=detectBike, font=font_btn).place(x=100, y=150)
Button(main, text="Detect Helmet", command=detectHelmet, font=font_btn).place(x=100, y=200)
Button(main, text="Detect Triple Riding", command=detectTripleRiding, font=font_btn).place(x=100, y=250)
Button(main, text="Exit", command=exitApp, font=font_btn, bg='red', fg='white').place(x=100, y=300)

textarea = Text(main, height=15, width=70, font=('times', 12))
textarea.place(x=10, y=360)

loadLibraries()
main.mainloop()
