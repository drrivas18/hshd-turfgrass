from spectral import *
import spectral.io.envi as envi
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
from scipy.signal import convolve



def aplicar_mascara(imagen, x, y, ancho, alto):
    # Crear una máscara del mismo tamaño que la imagen, inicializada en negro
    mascara = np.zeros_like(imagen, dtype=np.uint8)

    # Dibujar un rectángulo blanco (255) en la región de interés
    cv2.rectangle(mascara, (x, y), (x + ancho, y + alto), (255), -1)

    # Aplicar la máscara a la imagen original usando una operación bitwise
    imagen_mascara = cv2.bitwise_and(imagen, mascara)

    return imagen_mascara



def CortarHSI (name0, name, flag) :
    img1 = open_image(name0)
    # Definir los rangos de filas y columnas de la subimagen
    start_row, start_col = 100, 180  # Coordenadas iniciales
    num_rows, num_cols = 800, 780  # Dimensiones de la subimagen

    # Crear los rangos de filas y columnas
    rows = range(start_row, start_row + num_rows)
    cols = range(start_col, start_col + num_cols)

    # Leer la subimagen utilizando los rangos definidos
    img2 = img1.read_subimage(rows, cols)
    img3 = np.array(img2)

    GraphCajasBigote(img3, "Cesped recortado sin procesar")

    if (flag == True) :
        envi.save_image(name+".hdr", img3, dtype=np.uint16, interleave="bsq")

        with open(name+'.img', 'rb') as f:
            List = f.read()

        print(len(List))

        with open(name+'.dat', 'wb') as f:
            for i in range(0, len(List) - 1, 2):
                Cont = List[i + 1].to_bytes(1, byteorder="big")
                f.write(Cont)
                Cont = List[i].to_bytes(1, byteorder="big")
                f.write(Cont)

    return img2



def CortarBlan (name0, name, flag) :
    img1 = open_image(name0)
    # Definir los rangos de filas y columnas de la subimagen
    start_row, start_col = 15, 105  # Coordenadas iniciales
    num_rows, num_cols = 35, 35  # Dimensiones de la subimagen

    # Crear los rangos de filas y columnas
    rows = range(start_row, start_row + num_rows)
    cols = range(start_col, start_col + num_cols)

    # Leer la subimagen utilizando los rangos definidos
    img2 = img1.read_subimage(rows, cols)
    img3 = np.array(img2)

    GraphCajasBigote(img3, "Blanco")

    if (flag == True):
        envi.save_image(name+".hdr", img3, dtype=np.uint16, interleave="bsq")

        with open(name+'.img', 'rb') as f:
            List = f.read()

        print(len(List))

        with open(name+'.dat', 'wb') as f:
            for i in range(0, len(List) - 1, 2):
                Cont = List[i + 1].to_bytes(1, byteorder="big")
                f.write(Cont)
                Cont = List[i].to_bytes(1, byteorder="big")
                f.write(Cont)

    return img2


def GraphCajasBigote (img3, name):
    data = [img3[:, :, i].flatten() for i in range(img3.shape[2])]

    plt.boxplot(data)
    plt.title(name)
    plt.ylabel('Valores')
    plt.show()


def GraphLineal (img3) :
    #################Grafica de horizontal
    PL1 = []
    PL2 = []
    PL3 = []
    PL4 = []
    EjeX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    print(len(img3[:, 0, 0]))
    print(len(img3[0, :, 0]))
    print(len(img3[0, 0, :]))
    for k in range(len(img3[0, 0, :])):
        PL1.append(img3[17, 17, k])                      #lista de pixel central
        #PL2.append(img3[17, k, :])
        #PL3.append(img3[k, k, :])
    #print(len(PL1))
    #PL4 = PL1 + PL2 + PL3
    #for j in range(img3.shape[1] * 3):
    #    if j < 35:
    #        ax.plot(EjeX, (PL4[j]), j, color='r')
    #    elif j > 35 and j <= 70:
    #        ax.plot(EjeX, (PL4[j]), j, color='b')
    #    else:
    #        ax.plot(EjeX, (PL4[j]), j, color='g')
    #####################

    plt.plot(EjeX, PL1, label="intensidad", color="blue", marker="o")
    plt.xlim(-1, 21)  # Límite para el eje X (de 0 a 6)
    plt.ylim(0, 68000)  # Límite para el eje Y (de 0 a 12)
    plt.xlabel('longitud de onda')
    plt.ylabel('el valor de lambda')
    #ax.set_zlabel('la posicion en la diagonal')

    # Crear una figura
    #fig = plt.figure(figsize=(10, 6))

    # Crear un subplot 3D
    #ax = fig.add_subplot(111, projection='3d')



    # Mostrar leyenda
    plt.legend()

    # Mostrar la gráfica
    plt.show()



def CalculoErr (img2, FlagG) :
    img3 = np.array(img2)
    for L in range(len(img3[0, 0, :])):
        for Y in range(len(img3[0, :, 0])):
            for X in range(len(img3[:, 0, 0])):
                img3[X][Y][L] = img3[X][Y][L] >> 4
    ListaPromErr = []
    for L in range(len(img3[0, 0, :])):
        ListaPromErr.append(4095 - np.mean(img3[:, :, L]))
    if FlagG == True:
        GraphCajasBigote(img3, "Original")
    return ListaPromErr

def RepararImg (img4, Flag, ListaPromErr, name) :
    img5 = np.array(img4)
    Cubo3D = np.empty((img5.shape[0], img5.shape[1], img5.shape[2]), np.uint16)
    Cubo2D = np.empty((img5.shape[0], img5.shape[1]), np.uint8)
    for L in range(img5.shape[2]):
        Cubo3D[:, :, L] = img5[:, :, L] + ListaPromErr[L]

    print("break")

    if Flag == True:
        GraphCajasBigote(Cubo3D, "Cesped recortado y con offset de blanco")

    if (Flag == False) :
        envi.save_image("NewImg/"+name+".hdr", Cubo3D, dtype=np.uint16, interleave="bsq")

        with open("NewImg/"+name+'.img', 'rb') as f:
            List = f.read()
        f.close()
        print(len(List))


        with open("NewImg/"+name+'.dat', 'wb') as f:
            for i in range(0, len(List) - 1, 2):
                Cont = List[i + 1].to_bytes(1, byteorder="big")
                f.write(Cont)
                Cont = List[i].to_bytes(1, byteorder="big")
                f.write(Cont)
    else :
        ShowImg(Cubo3D)
    return Cubo3D


def ShowImg (img5) :
    img6 = np.array(img5)
    Cubo3D = np.empty((img6.shape[0], img6.shape[1], img6.shape[2]), np.uint16)
    Cubo2D = np.empty((img6.shape[0], img6.shape[1]), np.uint8)
    for L in range(len(img6[0, 0, :])):
        for Y in range(len(img6[0, :, 0])):
            for X in range(len(img6[:, 0, 0])):
                Cubo3D[X][Y][L] = img6[X][Y][L]
        Cubo2D = Cubo3D[:, :, L]
        # Mostrar la imagen en una ventana
        cv2.imshow('Imagen', Cubo2D)
        # Esperar a que se presione una tecla
        cv2.waitKey(0)
        # Cerrar todas las ventanas abiertas
        cv2.destroyAllWindows()