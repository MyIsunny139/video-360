.PHONY: help install dev lint format typecheck test test-cov clean run-demo run-calibrate run-preview run-gui

help:           ## 显示帮助
	@grep -E '^[a-zA-Z_-]+:.*##' Makefile | sort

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
	rm -rf build dist *.egg-info htmlcov .mypy_cache .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

run-gui:        ## 启动图形界面
	python -m video360 gui

run-demo:       ## 运行演示模式
	python -m video360 demo

run-calibrate:  ## 运行实时标定
	python -m video360 calibrate

run-preview:    ## 运行全景预览
	python -m video360 preview
