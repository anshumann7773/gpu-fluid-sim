# prints files so that they can be read back from the page
echo "==DATA"; tar c "$@" | xz -9e | base64 -w0; echo; echo "==END"
