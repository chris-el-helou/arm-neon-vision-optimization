//

// RK_Sabre.cpp

//

// Compilation : 

// >> g++ `pkg-config opencv --cflags` RK_Sabre.cpp -o RK_Projet `pkg-config opencv --libs`

//

// pour trouver le /dev/video? de la WebCam faire :

// List connected cameras with ls /dev/video*

// brancher la WebCam

// >> debian@SabreLite:~/Desktop$ ls /dev/video*

// ==>/dev/video4

//

// adapter la ligne :

//     capture = cvCreateCameraCapture( 4 );

//



/*

 * Code written by Vinz (GeckoGeek.fr) 14/03/2010

 * http://www.geckogeek.fr/lire-le-flux-dune-webcam-camera-video-avec-opencv.html

 * And modified by Rostom Kachouri; 16/02/2016

 * IN5E23

 */

 

#include <stdio.h>

#include <stdlib.h>

// OpenCV header



#include "highgui.h"

#include "cv.h"
// Macro d'échange pour le réseau de tri
#define SWAP(a,b) { if (a > b) { uchar t = a; a = b; b = t; } }

void RGB2Gray(int height, int width, int step_in, int step_out, int channels, uchar* Data_in, uchar* Data_out);
void filtre_median(int height, int width, int step, uchar* Data_in, uchar* Data_out) ;
void filtre_sobel(int height, int width, int step, uchar* Data_in, uchar* Data_out) ;


int main()

{ 
    // Images
     IplImage *Image_IN;
     IplImage *Image_OUT;
     IplImage *Image_Median;
     IplImage *Image_Sobel;
	 

    // Capture vidéo
    CvCapture *capture;

	// variables images
	int height,width,step,channels;		// Taille de l'image
	uchar *Data_in;						// pointeur des données Image_IN
	uchar *Data_out;					// pointeur des données Image_OUT
    uchar *Data_med;
    uchar *Data_sobel;
    
	int i,j,k;							// indices
    // Ouvrir le flux vidéo
    //capture = cvCreateFileCapture("/path/to/your/video/test.avi"); // chemin pour un fichier
    //capture = cvCreateFileCapture("/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_*");
    //capture = cvCreateFileCapture("/dev/v4l/by-path/platform-ci_hdrc.1-usb-0\:1.1\:1.0-video-index0");
//    capture = cvCreateFileCapture("/dev/web_cam0");
    //capture = cvCreateFileCapture("/dev/video0");
    capture = cvCreateCameraCapture( CV_CAP_ANY );
   // capture = cvCreateCameraCapture( 4 );

    // Vérifier si l'ouverture du flux est ok

    if (!capture) {
       printf("Ouverture du flux vidéo impossible !\n");
       return 1;
    }

    // Définition des fenêtres
	cvNamedWindow("Image_IN_Window", CV_WINDOW_AUTOSIZE);   // Image_IN
	cvNamedWindow("Image_OUT_Window", CV_WINDOW_AUTOSIZE); 	// Image_OUT
	// Positionnement des fenêtres
    cvMoveWindow("Image_IN_Window", 0,0);
    cvMoveWindow("Image_OUT_Window", 0,700);

	// Première acquisition
    Image_IN = cvQueryFrame(capture); 
    // Création de l'image de sortie
    Image_OUT = cvCreateImage(cvSize(Image_IN->width,Image_IN->height),  IPL_DEPTH_8U, 1); 	
    Image_Median = cvCreateImage(cvSize(Image_IN->width,Image_IN->height), IPL_DEPTH_8U, 1);
    Image_Sobel = cvCreateImage(cvSize(Image_IN->width,Image_IN->height), IPL_DEPTH_8U, 1);
    
    int step_gray = Image_OUT->widthStep/sizeof(uchar);
    int nb_frame = 0;
    // Boucle tant que l'utilisateur n'appuie pas sur la touche q (ou Q)

    while(nb_frame<250) {
		// On récupère une Image_IN
		Image_IN = cvQueryFrame(capture);
		// Dimension
		height    = Image_IN->height;
		width     = Image_IN->width;
		// distance entre les deux premiers pixels de lignes successives
		step      = Image_IN->widthStep;
		channels  = Image_IN->nChannels;
		// initialisation des pointeurs de donnée
		Data_in      = (uchar *)Image_IN->imageData; 
		Data_out = (uchar *) Image_OUT->imageData;
        Data_med = (uchar *)Image_Median->imageData;
        Data_sobel = (uchar *)Image_Sobel->imageData;
		
        //conversion RGB en niveau de gris
        RGB2Gray(height, width, step, step_gray, channels, Data_in, Data_out) ;
		
        //filtre median
        filtre_median(height, width, step_gray, Data_out, Data_med);

        // 2. Appel de Sobel (Data_med -> Data_sobel)
        filtre_sobel(height, width, step_gray, Data_med, Data_sobel);

        // On affiche l'Image_IN dans une fenêtre

		cvShowImage( "Image_IN_Window", Image_IN);
		cvShowImage( "Image_NIVEAU_DE_GRIS", Image_OUT);//niveau de gris
        cvShowImage( "Image_MEDIAN", Image_Median);//median
		cvShowImage( "Image_SOBEL", Image_Sobel);//sobel

		// On attend 5ms
        nb_frame++;
    }

 

    // Fermeture de l'acquisition Vidéo

	cvReleaseCapture(&capture);

   

	// Fermeture des fenêtres d'affichage

	cvDestroyWindow("Image_IN_Window");

    cvDestroyWindow("Image_NIVEAU_DE_GRIS");

    cvDestroyWindow("Image_MEDIAN");

    cvDestroyWindow("Image_SOBEL");

 

    return 0;

 

}



void RGB2Gray(int height, int width, int step_in, int step_out, int channels, uchar* Data_in, uchar* Data_out) 
{
    int i, j;
    for(i = 0; i < height; i++) {
        for(j = 0; j < width; j++) {
            // Calcul de l'index pour l'image couleur (RGB) et l'image grise
            int idx_in  = i * step_in + j * channels;
            int idx_out = i * step_out + j;

            // Conversion : 0.114*B + 0.587*G + 0.299*R
            Data_out[idx_out] = (uchar)(0.114 * Data_in[idx_in + 0] + 
                                        0.587 * Data_in[idx_in + 1] + 
                                        0.299 * Data_in[idx_in + 2]);
        }
    }
}

// --- FONCTION FILTRE MEDIAN ---
void filtre_median(int height, int width, int step, uchar* Data_in, uchar* Data_out) {
    int i, j;
    
    // On déplace les allocations de la fenêtre hors de la boucle interne
    uchar w0, w1, w2, w3, w4, w5, w6, w7, w8;

    for(i = 1; i < height - 1; i++) {
        // Optimisation accès mémoire : calcul de l'index de ligne une seule fois
        uchar* row_prev = &Data_in[(i-1) * step];
        uchar* row_curr = &Data_in[i * step];
        uchar* row_next = &Data_in[(i+1) * step];
        uchar* row_out  = &Data_out[i * step];

        for(j = 1; j < width - 1; j++) {
            // Chargement direct des 9 voisins
            w0 = row_prev[j-1]; w1 = row_prev[j]; w2 = row_prev[j+1];
            w3 = row_curr[j-1]; w4 = row_curr[j]; w5 = row_curr[j+1];
            w6 = row_next[j-1]; w7 = row_next[j]; w8 = row_next[j+1];

            // Réseau de tri optimal pour 9 éléments (Sartaj Sahni / Bose-Nelson)
            // Cette séquence de 19 comparaisons garantit de trouver la médiane en w4
            SWAP(w1, w2); SWAP(w4, w5); SWAP(w7, w8);
            SWAP(w0, w1); SWAP(w3, w4); SWAP(w6, w7);
            SWAP(w1, w2); SWAP(w4, w5); SWAP(w7, w8);
            SWAP(w0, w3); SWAP(w5, w8); SWAP(w4, w7);
            SWAP(w3, w6); SWAP(w1, w4); SWAP(w2, w5);
            SWAP(w4, w7); SWAP(w4, w2); SWAP(w6, w4);
            SWAP(w4, w2);

            row_out[j] = w4; // La médiane est maintenant dans w4
        }
    }
}

// --- FONCTION FILTRE SOBEL ---
void filtre_sobel(int height, int width, int step, uchar* Data_in, uchar* Data_out) {
    int i, j;
    
    for(i=1; i<height-1; i++) {
        for(j=1; j<width-1; j++) {
            // Gradient Horizontal Gx
            int gx = -1 * Data_in[(i-1)*step + (j-1)] + 1 * Data_in[(i-1)*step + (j+1)]
                     -2 * Data_in[(i)*step + (j-1)]   + 2 * Data_in[(i)*step + (j+1)]
                     -1 * Data_in[(i+1)*step + (j-1)] + 1 * Data_in[(i+1)*step + (j+1)];

            // Gradient Vertical Gy
            int gy = -1 * Data_in[(i-1)*step + (j-1)] - 2 * Data_in[(i-1)*step + (j)] - 1 * Data_in[(i-1)*step + (j+1)]
                     +1 * Data_in[(i+1)*step + (j-1)] + 2 * Data_in[(i+1)*step + (j)] + 1 * Data_in[(i+1)*step + (j+1)];

            // Norme et seuillage (ici seuil à 80 comme dans votre exemple)
            int val = abs(gx) + abs(gy);
            Data_out[i*step + j] = (val > 80) ? 255 : 0;
        }
    }
}