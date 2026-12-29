/*
 * RK_Sabre_Parallel_FPS.cpp
 */

#include <stdio.h>
#include <stdlib.h>
#include "highgui.h"
#include "cv.h"
#include <time.h>
#include <arm_neon.h>



void RGB2Gray(int height, int width, int step_in, int step_out, int channels, uchar* Data_in, uchar* Data_out);
void filtre_median(int height, int width, int step, uchar* Data_in, uchar* Data_out);
void filtre_sobel(int height, int width, int step, uchar* Data_in, uchar* Data_out);

int main() {
    char ESC_keyboard;
    ESC_keyboard = cvWaitKey(5);

    IplImage *Image_RAW, *Image_IN, *Image_OUT, *Image_Median, *Image_Sobel;
    CvCapture *capture;
   
    capture = cvCreateCameraCapture(CV_CAP_ANY);
    if (!capture) {
        printf("Erreur Webcam\n");
        return 1;
    }
    
    Image_RAW = cvQueryFrame(capture);
    Image_IN     = cvCreateImage(cvSize(Image_RAW->width, Image_RAW->height), IPL_DEPTH_8U, 3);
    Image_OUT    = cvCreateImage(cvSize(Image_RAW->width, Image_RAW->height), IPL_DEPTH_8U, 1);  
    Image_Median = cvCreateImage(cvSize(Image_RAW->width, Image_RAW->height), IPL_DEPTH_8U, 1);
    Image_Sobel  = cvCreateImage(cvSize(Image_RAW->width, Image_RAW->height), IPL_DEPTH_8U, 1);
   
    int step_gray = Image_OUT->widthStep/sizeof(uchar);

    
int nb_image=0;
    while(ESC_keyboard != 'q' && ESC_keyboard != 'Q' && nb_image<250) {
        nb_image++;
        // --- DEBUT DU CHRONO ---
        //double t = (double)cvGetTickCount();

        Image_RAW = cvQueryFrame(capture);
        if(!Image_RAW) break;

        cvCopy(Image_RAW, Image_IN, NULL);
        cvSetZero(Image_OUT);
        cvSetZero(Image_Median);
        cvSetZero(Image_Sobel);

        uchar *Data_in    = (uchar *)Image_IN->imageData;
        uchar *Data_out   = (uchar *)Image_OUT->imageData;
        uchar *Data_med   = (uchar *)Image_Median->imageData;
        uchar *Data_sobel = (uchar *)Image_Sobel->imageData;

        // Traitement
        RGB2Gray(Image_IN->height, Image_IN->width, Image_IN->widthStep, step_gray, Image_IN->nChannels, Data_in, Data_out);
        filtre_median(Image_IN->height, Image_IN->width, step_gray, Data_out, Data_med);
        filtre_sobel(Image_IN->height, Image_IN->width, step_gray, Data_med, Data_sobel);
        
        cvShowImage( "Image_IN_Window", Image_IN);
		cvShowImage( "Image_NIVEAU_DE_GRIS", Image_OUT);//niveau de gris
        cvShowImage( "Image_MEDIAN", Image_Median);//median
		cvShowImage( "Image_SOBEL", Image_Sobel);//sobel
        ESC_keyboard = cvWaitKey(1); // Reduit a 1ms pour ne pas brider les FPS
    }



 
    cvReleaseCapture(&capture);
    cvDestroyWindow("Image_IN_Window");
    cvDestroyWindow("Image_NIVEAU_DE_GRIS");
    cvDestroyWindow("Image_MEDIAN");
    cvDestroyWindow("Image_SOBEL");
    return 0;
}

// Les fonctions RGB2Gray, filtre_median et filtre_sobel restent identiques
// a la version precedente avec les #pragma omp parallel for schedule(static)

void RGB2Gray(int height, int width, int step_in, int step_out, int channels, uchar* Data_in, uchar* Data_out) {
    for(int i = 0; i < height; i++) {
        uchar* row_in = &Data_in[i * step_in];
        uchar* row_out = &Data_out[i * step_out];
        for(int j = 0; j < width; j++) {
            int base = j * channels;
            // Approximation entière rapide (77, 150, 29 correspondent aux poids Rec.601)
            row_out[j] = (uchar)((77 * row_in[base + 2] + 150 * row_in[base + 1] + 29 * row_in[base]) >> 8);
        }
    }
}




void filtre_median(int height, int width, int step, uchar* Data_in, uchar* Data_out) {
    for(int i = 1; i < height - 1; i++) {
        uchar* r0 = &Data_in[(i-1) * step];
        uchar* r1 = &Data_in[i * step];
        uchar* r2 = &Data_in[(i+1) * step];
        uchar* out = &Data_out[i * step];

        int j = 1;
        // On traite par blocs de 16 pixels
        for(; j <= width - 17; j += 16) {
            // Chargement des 9 vecteurs (16 pixels chacun)
            // Ligne précédente
            uint8x16_t p0 = vld1q_u8(&r0[j-1]);
            uint8x16_t p1 = vld1q_u8(&r0[j]);
            uint8x16_t p2 = vld1q_u8(&r0[j+1]);
            // Ligne courante
            uint8x16_t p3 = vld1q_u8(&r1[j-1]);
            uint8x16_t p4 = vld1q_u8(&r1[j]);
            uint8x16_t p5 = vld1q_u8(&r1[j+1]);
            // Ligne suivante
            uint8x16_t p6 = vld1q_u8(&r2[j-1]);
            uint8x16_t p7 = vld1q_u8(&r2[j]);
            uint8x16_t p8 = vld1q_u8(&r2[j+1]);

            // Réseau de tri de Bose-Nelson (16 pixels à la fois)
            #define VMINMAX(a, b) { \
                uint8x16_t min_v = vminq_u8(a, b); \
                uint8x16_t max_v = vmaxq_u8(a, b); \
                a = min_v; b = max_v; \
            }

            VMINMAX(p1, p2); VMINMAX(p4, p5); VMINMAX(p7, p8);
            VMINMAX(p0, p1); VMINMAX(p3, p4); VMINMAX(p6, p7);
            VMINMAX(p1, p2); VMINMAX(p4, p5); VMINMAX(p7, p8);
            VMINMAX(p0, p3); VMINMAX(p5, p8); VMINMAX(p4, p7);
            VMINMAX(p3, p6); VMINMAX(p1, p4); VMINMAX(p2, p5);
            VMINMAX(p4, p7); VMINMAX(p4, p2); VMINMAX(p6, p4);
            VMINMAX(p4, p2);

            // Stockage des 16 résultats
            vst1q_u8(&out[j], p4);
        }

        // Fin de ligne pour les pixels restants (si width n'est pas multiple de 16)
        for(; j < width - 1; j++) {
            uchar pix[9] = { r0[j-1], r0[j], r0[j+1], r1[j-1], r1[j], r1[j+1], r2[j-1], r2[j], r2[j+1] };
            for(int k=0; k<5; k++) {
                for(int l=k+1; l<9; l++) { if(pix[l] < pix[k]) { uchar t=pix[k]; pix[k]=pix[l]; pix[l]=t; } }
            }
            out[j] = pix[4];
        }
    }
}


void filtre_sobel(int height, int width, int step, uchar* Data_in, uchar* Data_out) {
    for(int i = 1; i < height - 1; i++) {
        uchar* r0 = &Data_in[(i-1) * step];
        uchar* r1 = &Data_in[i * step];
        uchar* r2 = &Data_in[(i+1) * step];
        uchar* out = &Data_out[i * step];

        for(int j = 1; j < width - 1; j++) {
            // GX = (p2+2p5+p8) - (p0+2p3+p6)
            int gx = (r0[j+1] + (r1[j+1] << 1) + r2[j+1]) - (r0[j-1] + (r1[j-1] << 1) + r2[j-1]);
            // GY = (p6+2p7+p8) - (p0+2p1+p2)
            int gy = (r2[j-1] + (r2[j] << 1) + r2[j+1]) - (r0[j-1] + (r0[j] << 1) + r0[j+1]);
           
            int val = abs(gx) + abs(gy);
            out[j] = (val > 80) ? 255 : 0;
        }
    }
}


