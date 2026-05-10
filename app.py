import streamlit as st
from sentence_transformer import fetch_req,detect_similarities,post_duplicates,create_requirement,delete_requirement

st.title("Requirement Similarity Detector")


#--Page 1--
if "openproject_url" not in st.session_state:
    st.subheader("Connect to OpenProject")

    url = st.text_input("Enter OpenProject URL ")
    token = st.text_input("Enter API Token", type="password")
    id = st.text_input("Enter Project ID")

    if st.button("Save & Continue"):
        if url.strip() and token.strip():
            st.session_state["openproject_url"] = url.strip()
            st.session_state["token"] = token.strip()
            st.session_state["id"] = id.strip()
            st.success("Saved! Scroll or rerun to continue.")
        else:
            st.error(" Required info missing.")
    st.stop()   

# --- PAGE 2 ---
openproject_url = st.session_state["openproject_url"]
token = st.session_state["token"]
id = st.session_state["id"]



if st.button("fetch requirements"):
    sentences,ids = fetch_req(openproject_url, id, token)
    st.session_state['sentences'] = sentences
    st.session_state['ids'] = ids
    st.success(f"Fetched {len(sentences)} requirements")
    st.table(sentences)

if "sentences" in st.session_state and st.button("Detect Similarities"):
    results, pairs = detect_similarities(st.session_state["sentences"])
    st.session_state["results"] = results
    st.session_state["pairs"] = pairs
    st.session_state["similarity_ran"] = True

if "results" in  st.session_state:
     st.subheader("Similar Requirements Found")
     for idx, (i,j) in enumerate (st.session_state["pairs"]):
        req1, req2, score, label, confidence = st.session_state["results"][idx]
        wp_id1 = st.session_state["ids"][i]
        wp_id2 = st.session_state["ids"][j]
        st.write(f"{req1} <-> {req2} ---{label}, {confidence:.2f} (similarity = {score:.2f})")
            
        if st.button(f"Post Comment for #{wp_id1}-{ wp_id2}", key=f"btn-{i}-{j}"):
            st.write("Button clicked")
            done = post_duplicates(i, j, st.session_state["ids"], openproject_url, token,label)
            st.success("Comment posted")
elif st.session_state.get("similarity_ran"):
    st.info("No duplicates detected above threshold.")


st.markdown("---")
st.subheader("Create New Requirement")

new_req = st.text_input("Requirement Text")

if st.button("Create Requirement"):
    status, txt = create_requirement(new_req, openproject_url, id, token)
    st.write(f"Status: {status}")
    st.write(txt)


st.markdown("---")
st.subheader("Delete Requirement")

delete_id = st.text_input("Work Package ID to Delete")

if st.button("Delete Requirement"):
    status, txt = delete_requirement(delete_id, openproject_url, token)
    st.write(f"Status: {status}")
    st.write(txt)