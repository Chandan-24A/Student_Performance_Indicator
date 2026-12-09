# For Data Cleaning and Feature engineering
import sys
import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler

from src.logger import logging
from src.exception import CustomException
from src.utils import save_object

from dataclasses import dataclass

@dataclass
class DataTransfromationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts','preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransfromationConfig()

    def get_data_transfromer_objects(self):

        logging.info("Entered Transformation Pipeline Method")
        try:
            num_features = ["reading score","writing score"]

            cat_features = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']


            logging.info("Iniatated pipeline Creattion")

            num_pipeline = Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="median")),
                    ("scaler",StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("onehotencoder",OneHotEncoder()),
                    ("scaler",StandardScaler(with_mean=False))
                ]
            )

            logging.info("numerical and categorical encoder Pipeline completed")

            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline",num_pipeline,num_features),
                    ("cat_pipeline",cat_pipeline,cat_features)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e,sys)


    def initiate_transformation_data(self,train_path,test_path):
        preprocessor_obj = self.get_data_transfromer_objects()

        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_feature_name = "math score"

            logging.info("Separating Input and output features")

            input_tarin_data_df = train_df.drop(columns=[target_feature_name])
            output_train_data_df = train_df[target_feature_name]

            input_test_data_df = test_df.drop(columns=[target_feature_name])
            output_test_data_df = test_df[target_feature_name]

            logging.info(
                f"Applying preprocessor transformation to the input train and test data"
            )

            train_data_arr = preprocessor_obj.fit_transform(input_tarin_data_df)
            test_data_arr = preprocessor_obj.transform(input_test_data_df)

            train_arr = np.c_[
                train_data_arr,np.array(output_train_data_df)
            ]
            test_arr = np.c_[
                test_data_arr,np.array(output_test_data_df)
            ]

            logging.info(f"Saving preprocessed object")

            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessor_obj
            )

            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e,sys)

    