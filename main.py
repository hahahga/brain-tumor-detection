import customtkinter as ctk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
from PIL import Image, ImageTk
import cv2
import tensorflow as tf
import os
import threading
import datetime 

# 设置customtkinter主题
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class BrainTumorDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🧠 脑瘤检测系统")
        self.root.geometry("1200x800")
        
        # 加载训练好的模型 - 修复加载错误
        self.model_loaded = False
        self.model = None
        self.load_model()
        
        self.setup_ui()
    
    def load_model(self):
        """安全加载模型，避免string indices错误"""
        model_path = r'D:\CSAI0002202.src\model\best_model.pth'
        try:
            if os.path.exists(model_path):
                # 使用PyTorch加载模型
                import torch
                # 修改导入路径
                import sys
                from pathlib import Path
                
                # 添加项目根目录到Python路径
                project_root = str(Path(__file__).parent.parent)
                if project_root not in sys.path:
                    sys.path.append(project_root)
                
                # 然后修改模型导入方式
                from train import AdvancedBrainTumorModel  # 直接导入而不是从src导入
                
                # 初始化模型结构
                self.model = AdvancedBrainTumorModel(num_classes=2)
                
                # 加载权重
                self.model.load_state_dict(torch.load(model_path))
                self.model.eval()  # 设置为评估模式
                self.model_loaded = True
                print("PyTorch模型加载成功！")
                
                # 添加标签映射修正标志
                self.fix_label_mapping = True  
            else:
                messagebox.showwarning("警告", f"模型文件不存在: {model_path}")
                self.model_loaded = False
        except Exception as e:
            self.model_loaded = False
            error_msg = f"加载模型失败: {str(e)}"
            messagebox.showwarning("警告", error_msg)
            print(f"错误详情: {e}")
    
    def setup_ui(self):
        """设置用户界面"""
        # 主框架
        main_frame = ctk.CTkFrame(self.root, corner_radius=15)
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # 标题
        title_label = ctk.CTkLabel(main_frame, text="🧠 脑瘤检测系统", 
                                  font=ctk.CTkFont(size=24, weight="bold"))
        title_label.pack(pady=(20, 30))
        
        # 选择文件夹部分
        folder_frame = ctk.CTkFrame(main_frame, corner_radius=10)
        folder_frame.pack(fill="x", padx=20, pady=(0, 20))
        
        ctk.CTkLabel(folder_frame, text="📁 测试图片文件夹:", 
                    font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=20, pady=(20, 5))
        
        test_folder_row = ctk.CTkFrame(folder_frame, fg_color="transparent")
        test_folder_row.pack(fill="x", padx=20, pady=(0, 10))
        
        self.test_folder_var = ctk.StringVar()
        test_entry = ctk.CTkEntry(test_folder_row, textvariable=self.test_folder_var, 
                                 width=400, placeholder_text="选择测试图片文件夹")
        test_entry.pack(side="left", padx=(0, 10))
        ctk.CTkButton(test_folder_row, text="浏览", width=80, 
                     command=self.browse_test_folder).pack(side="left")
        
        
        # 按钮区域
        button_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        button_frame.pack(pady=20)
        
        self.detect_btn = ctk.CTkButton(button_frame, text="🚀 开始检测", 
                                       command=self.start_detection,
                                       height=40, width=120,
                                       font=ctk.CTkFont(weight="bold"))
        self.detect_btn.pack(side="left", padx=10)
        
        ctk.CTkButton(button_frame, text="📊 查看结果", 
                     command=self.view_results,
                     height=40, width=120).pack(side="left", padx=10)
        
        ctk.CTkButton(button_frame, text="🗑️ 清空", 
                     command=self.clear_all,
                     height=40, width=120,
                     fg_color="#e74c3c", hover_color="#c0392b").pack(side="left", padx=10)
        
        # 进度条
        self.progress = ctk.CTkProgressBar(main_frame, mode='indeterminate', height=20)
        self.progress.pack(fill="x", padx=20, pady=(0, 20))
        self.progress.set(0)
        
        # 结果显示区域
        result_frame = ctk.CTkFrame(main_frame, corner_radius=10)
        result_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        
        ctk.CTkLabel(result_frame, text="📋 检测结果", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(15, 10))
        
        # 创建树状视图显示结果
        columns = ("文件名", "文件路径", "预测结果", "有脑瘤概率", "无脑瘤概率")
        
        
        # 状态标签
        self.status_label = ctk.CTkLabel(main_frame, text="就绪", 
                                        text_color="gray", font=ctk.CTkFont(size=12))
        self.status_label.pack(pady=(0, 10))
        
        # 如果模型加载失败，禁用检测按钮
        if not self.model_loaded:
            self.detect_btn.configure(state="disabled", text="❌ 模型未加载")
    
    def browse_test_folder(self):
        """选择测试图片文件夹"""
        folder_path = filedialog.askdirectory(title="选择测试图片文件夹")
        if folder_path:
            self.test_folder_var.set(folder_path)
    

    
    def start_detection(self):
        """开始检测脑瘤"""
        test_folder = self.test_folder_var.get()
        if not test_folder or not os.path.exists(test_folder):
            self._show_message("请先选择有效的测试图片文件夹")
            return
        
        if not self.model_loaded:
            self._show_message("模型未加载，请检查模型文件")
            return
        
        # 创建输出文件夹
        output_folder = os.path.join(test_folder, "检测结果")
        os.makedirs(output_folder, exist_ok=True)
        
        # 获取图片文件
        image_files = [f for f in os.listdir(test_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        if not image_files:
            self._show_message("未找到图片文件")
            return
        
        # 更新UI状态
        self.progress.start()
        self.detect_btn.configure(state="disabled")
        self._show_message(f"开始检测 {len(image_files)} 张图片...")
        
        # 在线程中运行检测
        threading.Thread(target=self._run_detection, 
                        args=(test_folder, output_folder, image_files), 
                        daemon=True).start()

    def _run_detection(self, test_folder, output_folder, image_files):
        """在后台线程中运行检测"""
        try:
            results = []
            correct_predictions = 0
            total_predictions = len(image_files)
            
            # 导入PyTorch
            import torch
            from torchvision import transforms
            
            # 定义图像预处理
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            for i, filename in enumerate(image_files):
                image_path = os.path.join(test_folder, filename)
                
                try:
                    # 加载和预处理图像
                    image = Image.open(image_path).convert('RGB')
                    image = transform(image)
                    image = image.unsqueeze(0)  # 添加batch维度
                    
                    # 使用PyTorch进行预测
                    with torch.no_grad():
                        outputs = self.model(image)
                        probs = torch.softmax(outputs, dim=1)
                        _, preds = torch.max(probs, 1)
                    
                    # 获取预测结果
                    has_tumor = preds.item() == 1  # 假设1表示有脑瘤
                    confidence = probs[0][preds].item()
                    
                    # 验证预测准确性（基于文件名）
                    true_label = "No" if "no" in filename.lower() or filename.startswith(("N", "n")) else "Yes"
                    is_correct = (has_tumor and true_label != "No") or (not has_tumor and true_label == "No")
                    if is_correct:
                        correct_predictions += 1
                    
                    result = {
                        'filename': filename,
                        'has_tumor': '是' if has_tumor else '否',
                        'confidence': f"{confidence:.6f}",
                        'true_label': true_label,
                        'is_correct': is_correct
                    }
                    results.append(result)
                    
                    # 更新进度
                    progress = (i + 1) / total_predictions
                    self.root.after(0, lambda p=progress: self.progress.set(p))
                    self._show_message(f"处理中: {i+1}/{total_predictions} - {filename}")
                    
                except Exception as e:
                    print(f"处理文件 {filename} 时出错: {e}")
                    continue
            
            # 计算准确率
            accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
            self._show_message(f"检测完成! 准确率: {accuracy:.2%}")
            
            # 保存结果
            self._save_results(results, output_folder, accuracy)
            
        except Exception as e:
            self._show_message(f"检测过程中出错: {str(e)}")
        finally:
            self._after_detection()
    
    def detect_images(self):
        """检测图片"""
        if not self.model_loaded:
            self._show_message("请先加载模型")
            return []
        
        test_folder = self.test_folder_var.get()
        if not test_folder or not os.path.exists(test_folder):
            self._show_message("请选择有效的测试图片文件夹")
            return []
        
        # 获取所有图片文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(test_folder, f"*{ext}")))
            image_files.extend(glob.glob(os.path.join(test_folder, f"*{ext.upper()}")))
        
        if not image_files:
            self._show_message("未找到图片文件")
            return []
        
        results = []
        total_files = len(image_files)
        
        # 创建输出文件夹
        output_folder = os.path.join(test_folder, "检测结果")
        os.makedirs(output_folder, exist_ok=True)
        
        # 处理每张图片
        for i, image_path in enumerate(image_files):
            try:
                # 加载和预处理图片
                image = Image.open(image_path)
                image = image.convert('RGB')
                
                # 调整大小为模型输入尺寸
                target_size = (224, 224)  # 根据你的模型输入尺寸调整
                image = image.resize(target_size)
                
                # 转换为numpy数组并归一化
                image_array = np.array(image) / 255.0
                image_array = np.expand_dims(image_array, axis=0)
                
                # 预测部分
                prediction = self.model.predict(image_array)
                
                # 添加标签映射修正
                if hasattr(self, 'fix_label_mapping') and self.fix_label_mapping:
                    # 修正标签映射：1=有脑瘤，0=无脑瘤
                    # 交换概率值，因为模型输出的是相反的映射
                    tumor_prob = prediction[0][1]  
                    no_tumor_prob = prediction[0][0] 
                    
                    # 根据修正后的概率判断结果
                    if tumor_prob > 0.6:
                        result = "有脑瘤"
                        confidence = tumor_prob
                    else:
                        result = "无脑瘤"
                        confidence = no_tumor_prob
                else:
                    # 原来的逻辑（如果没有标签映射问题）
                    if prediction[0][1] > 0.6:
                        result = "有脑瘤"
                        confidence = prediction[0][1]
                    else:
                        result = "无脑瘤"
                        confidence = prediction[0][0]
                
                # 保存结果
                filename = os.path.basename(image_path)
                result_data = {
                    'filename': filename,
                    'filepath': image_path,
                    'has_tumor': '是' if result == "有脑瘤" else '否',
                    'confidence': float(confidence),
                    'true_label': self._get_true_label(filename),  # 需要实现这个方法
                    'is_correct': self._check_prediction_accuracy(filename, result)  # 需要实现这个方法
                }
                results.append(result_data)
                
                # 更新进度
                progress = (i + 1) / total_files
                self.root.after(0, lambda p=progress: self.progress.set(p))
                self._show_message(f"处理中: {i+1}/{total_files} - {filename}")
                
            except Exception as e:
                print(f"处理图片 {image_path} 时出错: {str(e)}")
                continue
        
        return results

    def _create_highlight_image(self, img, filename, output_folder):
        """创建高亮标记的图像"""
        # 确保输出文件夹存在
        os.makedirs(output_folder, exist_ok=True)
        
        # 修复中文文件名编码问题
        try:
            filename = filename.encode('utf-8').decode('gbk')
        except:
            pass
        
        # 这里可以添加您的高亮逻辑，比如绘制边界框等
        output_path = os.path.join(output_folder, f"highlight_{filename}")
        cv2.imwrite(output_path, img)
        print(f"高亮图像已保存: {output_path}")
    
    def _save_results(self, results, output_folder, accuracy):
        """保存检测结果"""
        try:
            if results:
                csv_path = os.path.join(output_folder, "cla_pre.csv")
                # 修复DataFrame列名匹配问题
                df_data = []
                for result in results:
                    df_data.append([
                        result['filename'],
                        os.path.join(self.test_folder_var.get(), result['filename']),
                        '有脑瘤' if result['has_tumor'] == '是' else '无脑瘤',
                        float(result['confidence']) if result['has_tumor'] == '是' else 0.0,
                        1.0 - float(result['confidence']) if result['has_tumor'] == '是' else 1.0,
                        result['true_label'],
                        '正确' if result['is_correct'] else '错误'
                    ])
                
                df = pd.DataFrame(df_data, columns=["文件名", "文件路径", "预测结果", "有脑瘤概率", "无脑瘤概率", "真实标签", "预测正确性"])
                df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                
                # 保存准确率报告
                report_path = os.path.join(output_folder, "accuracy_report.txt")
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(f"检测准确率报告\n")
                    f.write(f"检测时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"总图片数: {len(results)}\n")
                    f.write(f"正确预测数: {sum(1 for r in results if r['is_correct'])}\n")
                    f.write(f"准确率: {accuracy:.2%}\n")
                
                self._show_message(f"检测完成！准确率: {accuracy:.2%}，结果已保存")
            else:
                self._show_message("检测完成，但未生成任何结果")
                
        except Exception as e:
            self._show_message(f"保存结果出错: {str(e)}")
        finally:
            # 恢复UI状态
            self._after_detection()

    def _after_detection(self):
        """检测完成后的UI恢复"""
        self.progress.stop()
        self.detect_btn.configure(state="normal")

    def _show_message(self, message):
        """线程安全的消息显示"""
        self.root.after(0, lambda: self.status_label.configure(text=message))
    
    def view_results(self):
        """查看检测结果"""
        test_folder = self.test_folder_var.get()
        if not test_folder:
            self._show_message("请先选择测试图片文件夹")
            return
        
        # 自动确定输出文件夹路径，而不是使用已删除的highlight_folder_var
        output_folder = os.path.join(test_folder, "检测结果")
        
        if not os.path.exists(output_folder):
            self._show_message("检测结果文件夹不存在，请先进行检测")
            return
        
        # 打开结果文件夹
        try:
            os.startfile(output_folder)
            self._show_message(f"已打开结果文件夹: {output_folder}")
        except Exception as e:
            self._show_message(f"打开文件夹失败: {str(e)}")
        
        results_file = os.path.join(output_folder, "detection_results.csv")
        if os.path.exists(results_file):
            # 用默认程序打开CSV文件
            os.startfile(results_file)
        else:
            messagebox.showwarning("警告", "未找到结果文件，请先进行检测")
    
    def clear_all(self):
        """清空所有输入"""
        self.test_folder_var.set("")
        self.highlight_folder_var.set("")
        self.progress.set(0)

# 运行应用
if __name__ == "__main__":
    root = ctk.CTk()
    app = BrainTumorDetectorApp(root)
    root.mainloop()




        

