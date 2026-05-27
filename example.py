from docx import Document

# 表格数据
table_data = [
    ["time", "lineID", "stationID", "deviceID", "status", "userID", "payType"],
    ["2019-01-05 09:43:21", "C", "37", "1760", "1", "Ab1b266f31dcd3e60d66fe0ed33e20b1c", "1"],
    ["2019-01-08 06:37:04", "B", "15", "805", "0", "Dfe8782d0207812e73059fa7123a47f68", "2"],
    ["2019-01-08 06:37:04", "A", "68", "3159", "1", "C549b6aefdc1ea365ec5346c0989a0864", "2"],
    ["2019-01-12 15:21:43", "C", "32", "407", "0", "Afa5faec484bcf3056fe02cea3609a2462", "2"],
    ["2019-01-13 20:35:34", "A", "12", "613", "1", "C73facef8975dbeac8640afecba0132eb2", "2"],
    ["2019-01-17 10:32:09", "B", "6", "213", "1", "Deca372dcea0981cfdc127fb10dac82b1", "1"],
    ["2019-01-18 22:14:21", "B", "31", "1032", "1", "D721bda01edbcfa28117bcb60elac6624", "1"],
    ["2019-01-21 07:16:51", "C", "23", "709", "1", "Afb821dcfe8021cedca712elhace3230fc", "2"],
]

# 创建文档
doc = Document()
doc.add_heading("表 3-1 用户刷卡数据", level=2)

# 添加表格
table = doc.add_table(rows=len(table_data), cols=len(table_data[0]))
table.style = "Table Grid"

# 填充数据
for row_idx, row_data in enumerate(table_data):
    for col_idx, cell_data in enumerate(row_data):
        table.cell(row_idx, col_idx).text = cell_data

# 保存文件
doc.save("用户刷卡数据.docx")