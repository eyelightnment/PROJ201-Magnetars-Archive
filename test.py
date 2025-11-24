# Function to compute ORB similarity with Lowe's ratio test
def compare(image1, image2):
    # Initialize ORB detector with more keypoints
    orb = cv2.ORB_create(nfeatures=1000)

    # Detect keypoints and descriptors
    kp1, des1 = orb.detectAndCompute(image1, None)
    kp2, des2 = orb.detectAndCompute(image2, None)

    # Check if either image has no descriptors
    if des1 is None or des2 is None:
        return 0

    # Use BFMatcher for matching descriptors
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # Match descriptors using KNN with ratio test (Lowe's ratio test)
    matches = bf.knnMatch(des1, des2, k=2)

    # Apply Lowe's ratio test for each match
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:  # Ensure there are two matches in the pair
            m, n = match_pair
            if m.distance < 0.75 * n.distance:  # Ratio test
                good_matches.append(m)

    # Return the number of good matches
    return len(good_matches)

