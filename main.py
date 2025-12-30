import cv2

thres = 0.45 # Threshold to detect object


cap = None
for i in range(3):  
    test_cap = cv2.VideoCapture(i)
    if test_cap.isOpened():
        cap = test_cap
        print(f"Camera found at index {i}")
        break
    test_cap.release()

if cap is None:
    print("No camera found!")
    exit()

cap.set(3,1280)
cap.set(4,720)
cap.set(10,70)

classNames= []
classFile = 'coco.names'
with open(classFile,'rt') as f:
    classNames = f.read().rstrip('\n').split('\n')

configPath = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
weightsPath = 'frozen_inference_graph.pb'

net = cv2.dnn_DetectionModel(weightsPath,configPath)
net.setInputSize(320,320)
net.setInputScale(1.0/ 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

# Create window and make it fullscreen
cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Output", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    success,img = cap.read()
    if not success or img is None:
        print("Failed to capture frame")
        break
    classIds, confs, bbox = net.detect(img,confThreshold=thres)
    
    # Apply NMS to remove duplicates
    indices = cv2.dnn.NMSBoxes(bbox.tolist(), confs.flatten().tolist(), thres, 0.4)
    classIds = classIds.flatten()[indices].reshape(-1, 1)
    confs = confs.flatten()[indices].reshape(-1, 1)
    bbox = bbox[indices]
    
    print(classIds,bbox)

    if len(classIds) != 0:
        for classId, confidence,box in zip(classIds.flatten(),confs.flatten(),bbox):
            cv2.rectangle(img,box,color=(0,255,0),thickness=2)
            if classId-1 < len(classNames):
                cv2.putText(img,classNames[classId-1].upper(),(box[0]+10,box[1]+30),
                cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)
            cv2.putText(img,str(round(confidence*100,2)),(box[0]+200,box[1]+30),
            cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)

    cv2.imshow("Output",img)
    cv2.waitKey(1)