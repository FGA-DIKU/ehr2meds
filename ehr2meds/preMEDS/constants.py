CODE = "code"
SUBJECT_ID = "subject_id"
ADMISSION = "admission"
DISCHARGE = "discharge"
TIMESTAMP = "timestamp"
FILENAME = "filename"
ROW_INDEX = "row_idx"
# Code and time are checked by MEDS-extract, where a null time marks a static event (e.g. sex).
MANDATORY_COLUMNS = [SUBJECT_ID]
LOCAL_TIMEZONE = "Europe/Copenhagen"
