import streamlit as st
from ultralytics import YOLO
from PIL import Image



# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="ImageSense AI",
    layout="wide"
)



# =====================================================
# PREMIUM AI UI CSS
# =====================================================

st.markdown("""
<style>


html, body, [class*="css"] {
    font-family: "JetBrains Mono", sans-serif;
}


.stApp {

    background:
    radial-gradient(
        circle at 10% 10%,
        #172554 0%,
        transparent 35%
    ),

    radial-gradient(
        circle at 90% 10%,
        #3b0764 0%,
        transparent 30%
    ),

    #070B14;

    color:white;

}



header {
    visibility:hidden;
}


footer {
    visibility:hidden;
}


.block-container {

    padding-top:3rem;

    max-width:1200px;

}



/* HERO */
/* HERO */
/* HERO */

.hero-title {

    text-align:center;

    font-size:56px;

    font-weight:550;

    letter-spacing:-1.5px;


    background:
    linear-gradient(
        90deg,
        #38bdf8,
        #818cf8,
        #c084fc
    );


    -webkit-background-clip:text;

    -webkit-text-fill-color:transparent;


    margin-bottom:12px;

}


.hero-subtitle {

    text-align:center;

    color:#94a3b8;

    font-size:20px;

    max-width:750px;

    margin:auto;

    line-height:1.7;

    font-weight:400;

}

/* GLASS PANEL */

.glass {

    background:
    rgba(255,255,255,0.06);


    border:
    1px solid rgba(255,255,255,0.12);


    backdrop-filter:
    blur(20px);


    border-radius:20px;


    padding:25px;


    box-shadow:
    0 20px 50px rgba(0,0,0,.4);

}


/* Upload */

[data-testid="stFileUploader"] {


    background:
    rgba(255,255,255,0.05);


    border:
    none;


    border-radius:
    18px;


    padding:
    15px;


}



/* Images */


.image-card {

    background:
    rgba(255,255,255,.05);


    border:
    1px solid rgba(255,255,255,.12);


    border-radius:
    20px;


    padding:
    15px;

}



/* Detection */


.detect-card {


    background:
    linear-gradient(
    145deg,
    #111827,
    #1e293b
    );


    border:
    1px solid rgba(56,189,248,.35);


    border-radius:
    16px;


    padding:
    20px;


}



.object {

    font-size:
    22px;

    font-weight:
    800;

}



.score {

    color:
    #cbd5e1;

    margin-top:
    8px;

}



.bar {

    height:
    8px;

    background:
    #1e293b;

    border-radius:
    10px;

    margin-top:
    12px;

}



.fill {

    height:
    8px;

    border-radius:
    10px;

    background:
    linear-gradient(
    90deg,
    #38bdf8,
    #c084fc
    );

}


</style>

""", unsafe_allow_html=True)



# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    return YOLO("yolov8s.pt")


model = load_model()



# =====================================================
# HERO
# =====================================================

st.markdown(

"""
<div class="hero-title">
ImageSense AI
</div>


<div class="hero-subtitle">

A deep learning project to explore how neural networks turn raw images into meaningful interpretations.

</div>

""",

unsafe_allow_html=True

)



st.write("")



# =====================================================
# UPLOAD FIRST
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)



# =====================================================
# DETECTION
# =====================================================

if uploaded_file:


    image = Image.open(uploaded_file)



    results = model(image)


    output = results[0].plot()



    col1, col2 = st.columns(2)



    with col1:

        st.markdown(
        """
        <div class="image-card">
        <h3>Original Image</h3>
        </div>
        """,
        unsafe_allow_html=True
        )


        st.image(
            image,
            use_container_width=True
        )



    with col2:


        st.markdown(
        """
        <div class="image-card">

        <h3>
        AI Interpretation
        </h3>

        </div>

        """,

        unsafe_allow_html=True
        )


        st.image(
            output,
            use_container_width=True
        )



    st.write("")



    st.subheader(
        "Detection Results"
    )



    detections = results[0].boxes



    if len(detections)==0:

        st.warning(
            "No objects detected."
        )


    else:


        cols = st.columns(3)



        for i, box in enumerate(detections):


            class_id = int(box.cls)

            confidence = float(box.conf)

            name = model.names[class_id]



            with cols[i % 3]:


                st.markdown(

                f"""

                <div class="detect-card">

                <div class="object">

                {name}

                </div>


                <div class="score">

                Confidence: {confidence:.1%}

               
                </div>


                </div>

                """,

                unsafe_allow_html=True

                )