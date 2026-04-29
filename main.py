import cv2

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(1)

while True:
    ret, img = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        rostro = img[y:y+h, x:x+w]
        img[y:y+h, x:x+w] = cv2.GaussianBlur(rostro, (99, 99), 30)

    cv2.imshow('img', img)
    if cv2.waitKey(30) == 27:
        break

cap.release()
cv2.destroyAllWindows()