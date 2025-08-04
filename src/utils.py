import pandas as pd

from footprint_dftools.clickhouse import ClickHouseConnection


class DataLoaderClickHouse:
    """Класс даталоадера для выполнения операций с ClickHouse"""

    def __init__(
        self,
        ch_host: str,
        ch_user: str,
        ch_pass: str,
    ):
        """
        Параметры:
            ch_host: хост ClickHouse
            ch_user: имя пользователя ClickHouse
            ch_pass: пароль пользователя ClickHouse
        """
        self.connection_class = ClickHouseConnection(
            host=ch_host, username=ch_user, password=ch_pass
        )

    def read_sql_raw(self, sql: str) -> pd.DataFrame:
        """
        Запрос к БД через фреймворк pandas
        Выполняет любые операции, читает sql строку

        Параметры:
            sql: sql запрос

        Возвращает:
            датафрейм с результатами запроса
        """
        return self.connection_class.read_database(sql)

    def read_sql_from_file(self, file_path: str, **kwargs) -> pd.DataFrame:
        """
        Запрос к БД через фреймворк pandas
        Выполняет любые операции, читает sql из файла

        Параметры:
            file_path: путь до sql файла
            kwargs: кварги для параметризации запроса

        Возвращает:
            датафрейм с результатами запроса
        """
        with open(file_path, "r") as f:
            sql = f.read()
        if kwargs:
            sql = sql.format(**kwargs)
        return self.connection_class.read_database(sql)

    def write_database(self, df: pd.DataFrame, table: str, scheme: str, **kwargs):
        """
        Запись пандас датафрейма
        в ClickHouse

        Параметры:
            df: pandas dataframe для записи
            table: имя таблица для записи
            schema: схема таблицы для записи
            kwargs: доп параметры метода DataFrame.to_sql()
        """
        self.connection_class.write_database(
            df=df, table=table, schema=scheme, index=False, if_exists="append", **kwargs,
        )
