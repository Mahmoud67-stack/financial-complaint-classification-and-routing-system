# Financial Complaint Classification and Routing System

Train a small CPU transformer to estimate a joint CFPB product and issue label from a complaint. Frequent label pairs are learned with inverse-square-root class weights. Training, validation and testing are separated by received date. A validation-derived confidence threshold routes uncertain cases to human review. Cases with urgent keyword cues also go to human review.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m unittest -v
python router.py --output complaint-router.pt
$env:COMPLAINT_MODEL = "complaint-router.pt"
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

POST a JSON object with `narrative` to `/route`. The API does not store narratives. If validation
cannot support the configured accuracy and sample minimum, the model sends all inputs to review.
The response includes a candidate product and issue plus an independently trained product-only
suggestion. The training command prints held-out accuracy and routing coverage. When the
validation gate yields zero coverage, every request goes to human review.

For a simpler reviewer-assistance baseline, run `python lexical.py --output complaint-lexical.joblib`
and set `COMPLAINT_LEXICAL_MODEL` to that path before starting the API. The class-weighted TF-IDF
models propose product and issue labels separately and always require human review. Load only
locally trained model files. Joblib archives can execute code when loaded.

On 473 held-out records received on or after May 22, 2026, this baseline reached 73.6% product
accuracy and 36.4% issue accuracy, compared with 33.4% and 15.0% for the respective training-set
majority labels. Balanced accuracy was 56.0% and 19.6%, respectively. The transformer reached
21.4% joint top-label accuracy and its validation gate selected no automatic routes. Human review
remains required. These results are specific to the pinned convenience sample.
Routing scores are softmax scores, not calibrated probabilities. The keyword urgency heuristic
does not assess actual harm or legal deadlines. Team names are illustrative. This is a human-review
demo, not a decision system for real complaints.

Training fetches the [CFPB Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)
and keeps at most 5,000 distinct narratives from the May 2026 snapshot. It is a convenience
sample, not representative of the market. The source archive is temporary. Narratives and model
artifacts stay local and are not included in this repository.
