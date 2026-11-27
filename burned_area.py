import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys
import time
import skimage
import tifffile
from skimage.feature import peak_local_max
from skimage.segmentation import flood


# Using classes to define image pipeline
# Code written by Emma Bennett for all functions unless indicate with "start of ref code", "end of ref code"
# reference for equations listed as applicable above code function

class Preliminary_Burned_Area:

    def __init__(self, img_pre, img_post, name):

        self.img_pre = img_pre
        self.img_post = img_post
        self.name = name
        self.row = img_post.shape[0]
        self.col = img_post.shape[1]
        self.chan = img_post.shape[2] 
        
    # calculate Normalized Difference Vegetation Index 
    # reference for index calc: Self-Adjusting Thresholding for Burnt Area Detection Based on Optical Images 
    # - https://www.mdpi.com/2073-445X/12/2/379#metrics 
    def ndvi(self): 

        #band 8 is NIR, this is matrix value 7
        #band 4 is Red, this is matrix value 3
        band8_pre = self.img_pre[:, :, 7]
        band4_pre = self.img_pre[:, :, 3]
        band8_post = self.img_post[:, :, 7]
        band4_post = self.img_post[:, :, 3]

        ndvi_pre = (band8_pre - band4_pre) / (band8_pre + band4_pre)
        ndvi_post = (band8_post - band4_post) / (band8_post + band4_post)
        plt_save(ndvi_post, "gray", "NDVI", f"outputs/{self.name}_output/{self.name}_ndvi.jpg", 2)

        ndvi_mask = np.zeros((self.row, self.col), dtype=np.uint8)

        # to be considered vegetaed the pre and post fire images must have an NDVI of less than 0.17 and a total difference between the two image of less than 0.4
        mask = (ndvi_pre < 0.17) & (ndvi_post < 0.17) & (np.abs(ndvi_pre - ndvi_post) < 0.04)
        ndvi_mask[mask] = 255
        plt_save(ndvi_mask, "gray", "NDVI Mask", f"outputs/{self.name}_output/{self.name}_ndvi_mask.jpg", 2)

        return ndvi_mask

    # calculate Normalized Difference Water Index 
    # reference for index calc: Self-Adjusting Thresholding for Burnt Area Detection Based on Optical Images 
    # - https://www.mdpi.com/2073-445X/12/2/379#metrics 
    def ndwi(self):

        #band 8 is NIR, this is matrix value 7
        #band 3 is Green, this is matrix value 2
        band8 = self.img_post[:, :, 7]
        band3 = self.img_post[:, :, 2]

        ndwi = (band3 - band8) / (band3 + band8)
        plt_save(ndwi, "gray", "NDWI", f"outputs/{self.name}_output/{self.name}_ndwi.jpg", 2)

        # typically >0 indicates strong likelihood of water, <0 indicates unlikely to be water
        ndwi_mask = ndwi
        ndwi_mask[ndwi >= 0] = 255
        ndwi_mask[ndwi < 0] = 0
        plt_save(ndwi_mask, "gray", "NDWI Mask", f"outputs/{self.name}_output/{self.name}_ndwi_mask.jpg", 2)

        return ndwi_mask

    # calculate Normalized Difference Snow Index 
    # reference for index calc: https://www.usgs.gov/landsat-missions/normalized-difference-snow-index
    def ndsi(self):

        #band 3 is Green, this is matrix value 2
        #band 11 is SWIR, this has a matrix value of 10
        band3 = self.img_post[:,:,2]
        band11 = self.img_post[:,:,10]

        ndsi = (band3 - band11)/(band3 + band11)
        plt_save(ndsi, "gray", "NDSI", f"outputs/{self.name}_output/{self.name}_ndsi.jpg", 2)

        # typically >0 indicates strong likelihood of snow or cloud, <0 indicates unlikely to be snow or cloud
        ndsi_mask = np.zeros((self.row, self.col), dtype=np.uint8)
        ndsi_mask[ndsi > 0] = 255
        ndsi_mask[ndsi <= 0] = 0
        plt_save(ndsi_mask, "gray", "NDSI Mask", f"outputs/{self.name}_output/{self.name}_ndsi_mask.jpg", 2)

        return ndsi_mask

    # Combining calculated indices into single mask to isolate from NBR calc
    def mask(self, ndvi_mask, ndwi_mask, ndsi_mask):

        mask = np.zeros((self.row, self.col), dtype=np.uint8)

        mask[ndvi_mask > 0] = 255
        mask[ndwi_mask > 0] = 255
        mask[ndsi_mask > 0] = 255

        plt_save(mask, "gray", "Total Mask", f"outputs/{self.name}_output/{self.name}_total_mask.jpg", 2)

        return mask

    # calculate Normalized Burn Ratio
    # reference for index calc: Self-Adjusting Thresholding for Burnt Area Detection Based on Optical Images 
    # - https://www.mdpi.com/2073-445X/12/2/379#metrics 
    def nbr(self):

        #band 8 is NIR, this is matrix value 7
        #band 12 is SWIR, this is matrix value 11
        band8_pre = self.img_pre[:,:,7]
        band12_pre = self.img_pre[:,:,11]
        band8_post = self.img_post[:,:,7] 
        band12_post = self.img_post[:,:,11] 

        nbr_pre = (band8_pre-band12_pre)/(band8_pre+band12_pre)
        nbr_post = (band8_post-band12_post)/(band8_post+band12_post)

        # get masks
        ndvi_mask = self.ndvi()
        ndwi_mask = self.ndwi()
        ndsi_mask = self.ndsi()
        tot_mask = self.mask(ndvi_mask, ndwi_mask, ndsi_mask)
        
        # mask out areas
        nbr_post[tot_mask == 255] = 1
        nbr_pre[tot_mask == 255] = 1
        plt_save(nbr_pre, "gray", "NBR Pre-Fire", f"outputs/{self.name}_output/{self.name}_nbr_pre.jpg", 2)
        plt_save(nbr_post, "gray", "NBR Post-Fire", f"outputs/{self.name}_output/{self.name}_nbr_post.jpg", 2)

        return nbr_post, tot_mask

    # Threshold using Yen thresholding method - reference skimage.filters
    # - https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.threshold_yen
    def threshold(self):
        
        nbr_post, tot_mask = self.nbr()

        # exclude masked areas in threshold calc
        threshold = skimage.filters.threshold_yen(nbr_post[tot_mask != 255])

        # plot histogram incl. line for threshold value
        bins = np.linspace(-1, 1, 50)
        fig, ax = plt.subplots(figsize=(5, 5)) 
        ax.hist(nbr_post.ravel(), bins=bins)
        ax.axvline(threshold, color='r')
        ax.set_title("NBR Post Fire Histogram")
        plt.savefig(f"outputs/{self.name}_output/{self.name}_nbr_histogram.jpg")
        plt.close()

        # threshold nbr_post
        thresh, nbr_mask = cv2.threshold(nbr_post, threshold, 1, cv2.THRESH_BINARY_INV)
        plt_save(nbr_mask, "gray", "NBR Mask", f"outputs/{self.name}_output/{self.name}_nbr_post_mask.jpg", 2)

        return nbr_mask, nbr_post, tot_mask

class Region_Growing:

    def __init__(self, name, nbr_mask, nbr_post, tot_mask):

        self.name = name
        self.row = nbr_mask.shape[0]
        self.col = nbr_mask.shape[1]
        self.nbr_mask = nbr_mask.astype(np.uint8)
        self.nbr_post = nbr_post
        self.tot_mask = tot_mask

    # Normalize NBR results for computation later with flood
    def norm_nbr(self):
                
        # Normalize our NBR post fire results
        nbr_post_norm = cv2.normalize(self.nbr_post, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype = cv2.CV_32F)
        plt.hist(nbr_post_norm.ravel(), bins=256)
        plt.title("Normalized NBR Histogram")
        plt.savefig(f"outputs/{self.name}_output/{self.name}_normalized_nbr_hist.jpg")
        plt.close()  

        return nbr_post_norm

    # Take distance transform of our NBR mask, this will help get rid of spurious detections
    def distance_transform(self):

        # Take distance transform and compute local maxima
        dist_transform = cv2.distanceTransform(self.nbr_mask, cv2.DIST_C, 3)
        plt_save(dist_transform, "gray", "Distance Transform", f"outputs/{self.name}_output/{self.name}_distance_transform.jpg", 2)

        return dist_transform

    # Extract local maxima, these will serve as seed points to our flood function
    def local_maxima(self, dist_transform):

        # Compute peak local maxima
        maxima = peak_local_max(dist_transform, min_distance=5)
        x = maxima[:,1] # cols coords
        y = maxima[:,0] # rows coords

        # get max of distance transform
        maxpt = np.max(dist_transform)

        # top 80% of pixels selected based on empirical trials
        # check each row, col of dist transform to see if it's above max
        seedX = x[dist_transform[y, x] > 0.2 * maxpt]
        seedY = y[dist_transform[y, x] > 0.2 * maxpt]
        
        # plot points on NBR mask to demonstrate
        fig, ax = plt.subplots(figsize=(5, 5)) 
        ax.imshow(self.nbr_mask, cmap="gray")
        ax.plot(seedX, seedY, 'r.')
        ax.set_title('Peak Local Maxima Markers')
        plt.savefig(f"outputs/{self.name}_output/{self.name}_local_maxima_markers.jpg")
        plt.close()

        return seedX, seedY

    # Apply the flood algorithm to get final burn segmentation results
    def regions(self):

        # Normalize NBR results
        nbr_post_norm = self.norm_nbr()

        # Take distance transform
        dist_transform = self.distance_transform()

        # Get local maxima points, seeds for our flood function
        seedX, seedY = self.local_maxima(dist_transform) 

        # Create an empty image to store our flood results
        floods = np.zeros((self.row, self.col))

        # Specify the tolerance to use in flood function
        tol = np.median(nbr_post_norm)//6 #using a tolerance of a % the median pixel value

        for i in range(len(seedX)):
            output = flood(nbr_post_norm, (seedY[i], seedX[i]), tolerance=tol)
            floods = floods + (output == True)
        floods[floods > 0] = 1

        plt.imshow(floods, cmap = "gray")
        plt.title("Burned Area Delineation Mask")
        plt.savefig(f"outputs/{self.name}_output/{self.name}_flood_results.jpg")
        plt.close()

        return floods

# UTILITY FUNCTIONS

# Test error against ground_truth_mask (ref) using True Positive, True Negative, False Positive, False Negative
# Severity value parameter is only passed if we want to test the error for a specific severity category on the ground truth mask
def error(ref, test, severity_value=0):

    true_pos = np.sum((ref > severity_value) & (test > 0)) # both are indicating a burned pixel
    true_neg = np.sum((ref == 0) & (test == 0)) # both are indicating an unburned pixel
    false_pos = np.sum((ref == 0) & (test > 0)) # disagreement, test indicates burned falsely
    false_neg = np.sum((ref > severity_value) & (test == 0)) # disagreement, test indicates unburned falsely

    precision = true_pos / (true_pos + false_pos) 
    recall = true_pos / (true_pos + false_neg) 
    accuracy = (true_pos + true_neg) / (true_pos + false_pos + true_neg + false_neg)

    return precision*100, recall*100, accuracy*100

# Save and show function used to reduce lines of code
def plt_save(img, cmap, title, save_title, save=0):
    
    plt.imshow(img, cmap=cmap)
    plt.title(title)
    if(save == 0): # for saving and showing image input 0
        plt.savefig(save_title)
        plt.show()
        plt.close()
    elif(save == 1): # for just showing image input 1
        plt.show()
        plt.close()
    elif(save == 2): # for just saving input 0
        plt.savefig(save_title)
        plt.close()

# Used to read images in from original dataset file structure slightly more efficiently
def read_images(name, date_post_fire, date_pre_fire, folder_name):

    post_fire = tifffile.imread(f"data/{folder_name}/sentinel2_{date_post_fire}.tiff")
    pre_fire = tifffile.imread(f"data/{folder_name}/sentinel2_{date_pre_fire}.tiff")
    ground_truth_mask = cv2.imread(f"data/{folder_name}/{folder_name}_mask.png", 0)

    if post_fire is None or pre_fire is None or ground_truth_mask is None:
        sys.exit(f"Error! Could not read the images for {name}.")

    return post_fire, pre_fire, ground_truth_mask

# Main function to input image set info and run the pipeline 
def main():
    
    # All data necessary to read in images stored in data structure
    image_test_set = [
        ("madeira", "2017-07-04", "2017-05-25", "EMSR207_06MADEIRA_02GRADING_MAP_v2_vector"),
        ("orvalho", "2017-07-04", "2017-06-04", "EMSR207_10ORVALHO_02GRADING_MAP_v2_vector"),
        ("olmeta", "2017-08-02", "2017-06-13", "EMSR214_01OLMETA_02GRADING_MAP_v2_vector"),
        ("seguradelasierra", "2017-08-17", "2017-07-18", "EMSR219_01SEGURADELASIERRA_02GRADING_MAP_v1_vector"),
        ("ogliastro", "2017-08-15", "2017-07-06", "EMSR221_01OGLIASTRO_02GRADING_MAP_v2_vector"),
        ("almadendelaplata", "2017-09-19", "2017-07-31", "EMSR239_05ALMADENDELAPLATAOVERVIEW_02GRADING_MAP_v1_vector"),
        ("a0104gra", "2019-07-24", "2018-08-13", "EMSR372_AOI04_GRA_PRODUCT_r1_RTP01_v3_vector"),
        ("sanvitolocapo", "2017-07-17", "2017-05-31", "EMSR213_07SANVITOLOCAPO_02GRADING_MAP_v2_vector"),
        ("loscabezudos", "2017-07-01", "2017-06-01", "EMSR209_03LOSCABEZUDOS_02GRADING_MAP_v1_vector"),
        ("chozasdelapoleosa", "2017-07-01", "2017-06-01", "EMSR209_04CHOZASDELAPOLEOSA_02GRADING_MAP_v1_vector"),
        ("pinodeloro", "2017-08-03", "2017-07-14", "EMSR248_01PINODELORO_02GRADING_MAP_v1_vector"),
        ("loscollados", "2017-08-04", "2017-06-28", "EMSR216_01LOSCOLLADOS_02GRADING_MAP_v1_vector"),
        ("vesuvio", "2017-07-17", "2017-06-27", "EMSR213_01VESUVIO_02GRADING_MAP_v2_vector"),
        ("moguer", "2017-07-01", "2017-06-01", "EMSR209_01MOGUER_02GRADING_MAP_v2_vector"),
        ("messina", "2017-07-14", "2017-06-04", "EMSR213_10MESSINA_02GRADING_MAP_v1_vector"),
        ("nerva", "2018-08-05", "2018-07-16", "EMSR302_01NERVA_02GRADING_MAP_v1_vector"),
        ("encinedo", "2017-09-02", "2017-07-24", "EMSR227_01ENCINEDO_02GRADING_MAP_v2_vector"),
        ("sonejawest", "2017-07-05", "2017-05-26", "EMSR211_01SONEJAWEST_02GRADING_MAP_v1_vector"),
        ("soneja", "2017-07-05", "2017-05-26", "EMSR211_02SONEJA_02GRADING_MAP_v1_vector"),
        ("corporales", "2017-09-02", "2017-07-14", "EMSR227_02CORPORALES_02GRADING_MAP_v2_vector"),
        ("pampilhosadaserra", "2017-07-04", "2017-06-04", "EMSR207_03PAMPILHOSADASERRA_02GRADING_MAP_v2_vector"),
        ("cernachedobon", "2017-07-04", "2017-05-15", "EMSR207_08CERNACHEDOBONJARDIM_02GRADING_MAP_v2_vector"),
        ("torrepedro", "2017-08-04", "2017-07-03", "EMSR216_02TORREPEDRO_02GRADING_MAP_v1_vector"),
        ("elcalar", "2017-08-04", "2017-07-03", "EMSR216_05ELCALAR_02GRADING_MAP_v2_vector"),
        ("marinhagrande", "2017-10-17", "2017-09-12", "EMSR250_01MARINHAGRANDE_02GRADING_MAP_v2_vector"),
        ("sllatine", "2017-08-20", "2017-07-01", "EMSR217_03SLLATINE_02GRADING_MAP_v2_vector"),
        ("perenadeliaribera", "2017-10-22", "2017-09-12", "EMSR254_03PERENADELARIBERA_02GRADING_MAP_v2_vector"),
        ("francofonte", "2017-07-14", "2017-06-04", "EMSR213_03FRANCOFONTE_02GRADING_MAP_v1_vector"),
        ("naso", "2017-08-06", "2017-06-17", "EMSR213_11NASO_02GRADING_MAP_v1_vector"),
        ("lousa", "2017-07-04", "2017-06-04", "EMSR207_02LOUSA_02GRADING_MAP_v2_vector"),
        ("avelar", "2017-07-04", "2017-05-25", "EMSR207_04AVELAR_02GRADING_MAP_v2_vector"),
        ("etnanord", "2017-07-14", "2017-06-04", "EMSR213_12ETNANORD_02GRADING_MAP_v1_vector")
    ]
    
    # Create empty vectors to store precision, recall, accuracy, and computation time
    p = []
    r = []
    a = []
    timer = []

    for image in image_test_set:

        # Get image information
        name, post_fire_date, pre_fire_date, folder = image

        os.makedirs(f"outputs/{name}_output", exist_ok=True)

        # Read images using read_images function
        post_fire, pre_fire, ground_truth_mask = read_images(name, post_fire_date, pre_fire_date, folder)

        # Initialize pipeline Part 1 - Preliminary_Burned_Area with the read images
        prelim_burned_area = Preliminary_Burned_Area(pre_fire, post_fire, name)
        
        # Get initial burned area 
        nbr_mask, nbr_post, tot_mask = prelim_burned_area.threshold()
        
        # Initialize pipeline Part 2 - Region_Growing with ground truth mask and results from thresholding in part one
        region_growing = Region_Growing(name, nbr_mask, nbr_post, tot_mask)

        # Get final region growing results (including time for function)
        start = time.time() 
        flood_results = region_growing.regions()
        end = time.time()
        timer.append(end-start) 

        # Compute error
        precision, recall, accuracy = error(ground_truth_mask, flood_results)
        print(f"The final burned area for the {name} fire, the precision percent is {precision: .2f}, the recall percent is {recall: .2f}, and the accuracy percent is {accuracy: .2f}")
        
        # Plot my results versus the ground truth
        f, ax = plt.subplots(ncols=2, figsize=(7, 3))
        plt.suptitle("Comparison of Results with Ground Truth Mask")
        ax[0].imshow(flood_results, cmap="gray")
        ax[1].imshow(ground_truth_mask, cmap="gray")
        f.tight_layout()
        plt.savefig(f"outputs/{name}_output/{name}_results_and_ground_truth.jpg")
        plt.close()

        # Add calculated precision, recall and accuracy to array
        p.append(precision)
        r.append(recall)
        a.append(accuracy)

    # Print total preciaion, recall and accuracy as well as total time
    print(f"The total for all {len(p)} tests the average precision is {np.mean(p): .2f} percent, recall is {np.mean(r): .2f} percent, and accuracy is {np.mean(a): .2f} percent")
    print(f"The total computation time is {np.sum(timer): .2f} seconds")



if __name__ == "__main__":
    main()