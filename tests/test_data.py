from io import BytesIO
from unittest.mock import patch

from train import read_training_data


def test_read_training_data_preserves_listing_ids():
    csv_data = b"listing_id,price\n00123,120.50\n00456,89.00\n"

    with patch("train.boto3.client") as mock_client:
        s3 = mock_client.return_value
        s3.get_object.return_value = {"Body": BytesIO(csv_data)}
        data = read_training_data()

    assert data["listing_id"].tolist() == ["00123", "00456"]
    assert data["price"].tolist() == [120.50, 89.00]
