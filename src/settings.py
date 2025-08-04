from pydantic_settings import BaseSettings
from pydantic import Field


class ClickHouseSettings(BaseSettings):
    click_host: str = Field('10.120.1.11', env='HOST')

    click_username: str = Field('poyakuba', env='USERNAME')

    click_password: str = Field('CZ1Bl3xcImNpOLp9x', env='PASSWORD')
