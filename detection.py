import cv2
import numpy as np
classes = ["Background", "Aeroplane", "Bicycle", "Bird", "Boat","Bottle",
        "Bus", "Car", "Cat", "Chair", "Cow", "DiningTable", "Dog", "Horse",
        "Motorbike", "Person", "PottedPlant", "Sheep", "Sofa", "Train", "TvMonitor"]
border_col = np.random.uniform(0,100,size=(len(classes),3))
net = cv2.dnn.readNetFromCaffe("MobileNetSSD/MobileNetSSD.prototxt","MobileNetSSD/MobileNetSSD.caffemodel")
cap = cv2.VideoCapture("101.mp4")
while (cap.isOpened()) :
    check , frame = cap.read()
    frame = cv2.resize(frame,(840,560))
    if check == True :
        (h,w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame,0.007843,(300,300),127.5)
        net.setInput(blob)
        detections = net.forward()
        for i in np.arange(0,detections.shape[2]) :
            percent = detections[0,0,i,2]
            if percent > 0.8 :
                class_index = int(detections[0,0,i,1])
                box = detections[0,0,i,3:7] * np.array([w,h,w,h])
                (startX , startY , endX , endY) = box.astype("int")
                label = "{} [{:.2f}%]".format(classes[class_index] , percent * 100)
                cv2.rectangle(frame,(startX , startY) , (endX , endY) , border_col[class_index] , 2)
                cv2.rectangle(frame,(startX - 1 , startY - 30) , (endX + 1 , startY) , border_col[class_index] , cv2.FILLED)
                y = startY - 15 if startY - 15 > 15 else startY + 15
                cv2.putText(frame,label,(startX + 20 , y + 5) , cv2.FONT_HERSHEY_DUPLEX,0.6,(255,255,255),1)
        cv2.imshow("Output" , frame)
        if cv2.waitKey(10) & 0xFF == ord("e") :
            break
    else :
        break
cap.release()
cv2.destroyAllWindows()