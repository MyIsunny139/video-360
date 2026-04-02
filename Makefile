.PHONY: help install dev lint format typecheck test test-cov clean run-demo

help:           ## 显示帮助
	@findstr /R "^[a-zA-Z_-]*:.*##" Makefile

install:        ## 安装项目依赖
	pip install -r requirements.txt

dev:            ## 安装开发环境（含 lint/test/pre-commit）
	pip install -e ".[dev]"
	pre-commit install

lint:           ## 代码检查
	ruff check video360/ tests/

format:         ## 代码格式化
	ruff format video360/ tests/
	ruff check --fix video360/ tests/

typecheck:      ## 类型检查
	mypy video360/

test:           ## 运行测试
	pytest

test-cov:       ## 运行测试 + 覆盖率报告
	pytest --cov=video360 --cov-report=term-missing --cov-report=html

clean:          ## 清理构建产物
	if exist build rmdir /s /q build
	if exist dist rmdir /s /q dist
	if exist *.egg-info rmdir /s /q *.egg-info
	if exist htmlcov rmdir /s /q htmlcov
	if exist .mypy_cache rmdir /s /q .mypy_cache
	if exist .pytest_cache rmdir /s /q .pytest_cache
	if exist .ruff_cache rmdir /s /q .ruff_cache
	for /r %%d in (__pycache__) do @if exist "%%d" rmdir /s /q "%%d"

run-demo:       ## 运行演示模式
	python -m video360 demo

run-calibrate:  ## 运行实时标定
	python -m video360 calibrate

run-preview:    ## 运行全景预览
	python -m video360 preview
